"""Bounded prepared-statement reuse, never reuse a transaction or authorization view."""

import sqlite3
from collections import OrderedDict
from functools import wraps
from threading import RLock, get_ident


class LexicalPrefixes:
    """Untrusted FTS results only, valid for this connection's SQLite snapshot."""
    def __init__(self,maximum=8*1024*1024):
        self.maximum=maximum;self.stamp=None;self.entries=OrderedDict();self.bytes=0
    def clear(self):
        self.entries.clear();self.bytes=0;self.stamp=None
    def lookup(self,stamp,key):
        if self.stamp!=stamp:self.clear();self.stamp=stamp
        saved=self.entries.get(key)
        if saved is not None:self.entries.move_to_end(key);return saved[0]
        return None
    def save(self,key,rows):
        size=sum(128+len(r['id'])*4+len(r['tokens'])*4 for r in rows)
        if size>self.maximum:return
        previous=self.entries.pop(key,None)
        if previous:self.bytes-=previous[1]
        while self.entries and (self.bytes+size>self.maximum or len(self.entries)>=32):
            _,old=self.entries.popitem(last=False);self.bytes-=old[1]
        self.entries[key]=(rows,size);self.bytes+=size


class ReadCursor(sqlite3.Cursor):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._thread=get_ident()
    def _check(self):
        if get_ident()!=self._thread:raise sqlite3.ProgrammingError('Cursor belongs to another thread')
    def execute(self,sql,*args,**kwargs):
        self._check();self.connection.before_statement(sql)
        return super().execute(sql,*args,**kwargs)
    def executemany(self,*args,**kwargs):
        self._check();self.connection.unsafe=True
        return super().executemany(*args,**kwargs)
    def executescript(self,*args,**kwargs):
        self._check();self.connection.unsafe=True;self.connection.role_cache={}
        return super().executescript(*args,**kwargs)
    def fetchone(self):self._check();return super().fetchone()
    def fetchmany(self,*args):self._check();return super().fetchmany(*args)
    def fetchall(self):self._check();return super().fetchall()
    def __next__(self):self._check();return super().__next__()


class ReadConnection(sqlite3.Connection):
    def begin_lease(self):
        self.role_cache={};self.cursors=[];self.unsafe=False;self.initial_changes=self.total_changes
        if not hasattr(self,'lexical_prefixes'):self.lexical_prefixes=LexicalPrefixes()

    def before_statement(self,sql):
        token=sql.lstrip().split(None,1)[0].upper() if sql.strip() else ''
        if token in ('BEGIN','COMMIT','ROLLBACK','SAVEPOINT','RELEASE'):
            self.role_cache={}
            if token in ('ROLLBACK','SAVEPOINT','RELEASE'):self.lexical_prefixes.clear()
        if token not in ('SELECT','WITH','EXPLAIN','BEGIN','COMMIT','ROLLBACK'):
            readonly_pragma=token=='PRAGMA' and '=' not in sql and sql.split(None,1)[-1].lower().split('(',1)[0].strip() in {
                'data_version','table_info','index_info','index_list','foreign_key_check','quick_check','integrity_check','compile_options'}
            if not readonly_pragma:self.unsafe=True
    def cursor(self,*args,**kwargs):
        cursor=super().cursor(*args,**({'factory':ReadCursor,**kwargs}))
        if hasattr(self,'cursors'):self.cursors.append(cursor)
        return cursor

    def execute(self,sql,*args,**kwargs):
        return self.cursor().execute(sql,*args,**kwargs)

    def executemany(self,*args,**kwargs):
        self.unsafe=True
        return super().executemany(*args,**kwargs)

    def executescript(self,*args,**kwargs):
        self.unsafe=True
        return super().executescript(*args,**kwargs)

    def commit(self):
        self.role_cache={};self.lexical_prefixes.clear()
        return super().commit()

    def rollback(self):
        self.role_cache={};self.lexical_prefixes.clear()
        return super().rollback()


class Lease:
    """An escaped reference becomes unusable once its transaction scope finishes."""
    def __init__(self,connection):
        object.__setattr__(self,'_connection',connection);object.__setattr__(self,'_active',True)
        object.__setattr__(self,'_thread',get_ident())
    def __getattr__(self,name):
        if not self._active:raise sqlite3.ProgrammingError('Database lease has ended')
        if get_ident()!=self._thread:raise sqlite3.ProgrammingError('Database lease belongs to another thread')
        value=getattr(self._connection,name)
        if name in ('row_factory','text_factory'):return value
        if not callable(value):return value
        @wraps(value)
        def scoped(*args,**kwargs):
            if not self._active:raise sqlite3.ProgrammingError('Database lease has ended')
            if get_ident()!=self._thread:raise sqlite3.ProgrammingError('Database lease belongs to another thread')
            if name in ('create_function','create_aggregate','create_window_function','create_collation',
                        'enable_load_extension','load_extension','deserialize'):
                self._connection.unsafe=True
            result=value(*args,**kwargs)
            return CursorLease(self,result) if isinstance(result,sqlite3.Cursor) else result
        return scoped
    def __setattr__(self,name,value):
        if name.startswith('_'):object.__setattr__(self,name,value)
        else:
            if not self._active:raise sqlite3.ProgrammingError('Database lease has ended')
            if get_ident()!=self._thread:raise sqlite3.ProgrammingError('Database lease belongs to another thread')
            self._connection.unsafe=True
            setattr(self._connection,name,value)


class CursorLease:
    def __init__(self,lease,cursor):
        self._lease,self._cursor=lease,cursor
    def __setattr__(self,name,value):
        if name.startswith('_'):object.__setattr__(self,name,value)
        else:self._check();setattr(self._cursor,name,value)
    def _check(self):
        if not self._lease._active:raise sqlite3.ProgrammingError('Database lease has ended')
        if get_ident()!=self._lease._thread:raise sqlite3.ProgrammingError('Cursor belongs to another thread')
    @property
    def connection(self):
        self._check();return self._lease
    def __getattr__(self,name):
        self._check();value=getattr(self._cursor,name)
        if name=='row_factory':return value
        if not callable(value):return value
        @wraps(value)
        def scoped(*args,**kwargs):
            self._check();result=value(*args,**kwargs)
            return CursorLease(self._lease,result) if isinstance(result,sqlite3.Cursor) else result
        return scoped
    def __iter__(self):self._check();return self
    def __next__(self):self._check();return next(self._cursor)


class ReadPool:
    def __init__(self,path,maximum=4):
        self.path,self.maximum=path,maximum;self._lock=RLock();self._idle=[]
    def acquire(self):
        stat=self.path.stat();identity=(stat.st_dev,stat.st_ino)
        with self._lock:
            while self._idle:
                stamp,connection=self._idle.pop()
                if stamp==identity:
                    connection.begin_lease();return connection,identity
                connection.close()
        connection=sqlite3.connect(self.path,timeout=5,check_same_thread=False,factory=ReadConnection,cached_statements=256)
        connection.row_factory=sqlite3.Row
        connection.execute('PRAGMA foreign_keys = ON')
        connection.begin_lease()
        return connection,identity
    def release(self,connection,identity):
        for cursor in connection.cursors:
            try:cursor.close()
            except sqlite3.Error:pass
        connection.cursors=[];connection.role_cache={}
        connection.set_trace_callback(None);connection.set_progress_handler(None,0);connection.set_authorizer(None)
        with self._lock:
            if connection.unsafe or connection.total_changes!=connection.initial_changes or connection.in_transaction or len(self._idle)>=self.maximum:
                connection.close()
            else:self._idle.append((identity,connection))
    def close(self):
        with self._lock:
            while self._idle:self._idle.pop()[1].close()
    def __del__(self):
        try:self.close()
        except Exception:pass
