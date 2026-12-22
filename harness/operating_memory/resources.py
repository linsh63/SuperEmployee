"""Bounded content/tokenizer caches. These hold no ACL or current-version decisions."""

from collections import OrderedDict
from threading import RLock
from weakref import WeakKeyDictionary


class Resources:
    def __init__(self):
        self.lock=RLock();self.tokenizer=None;self.terms=OrderedDict();self.documents=OrderedDict()

    def get_terms(self,text,compute):
        with self.lock:
            if text in self.terms:
                self.terms.move_to_end(text);return list(self.terms[text])
        result=compute()
        with self.lock:
            self.terms[text]=tuple(result)
            while len(self.terms)>4096:self.terms.popitem(last=False)
        return result

    def document(self,store,service,source_id,digest,subject):
        key=(source_id,digest,subject)
        with self.lock:
            if key in self.documents:
                self.documents.move_to_end(key);return self.documents[key]
        body=store.blobs.path(digest).read_text(encoding='utf-8').strip()
        result=(body,set(service._terms(subject+' '+body)))
        with self.lock:
            self.documents[key]=result
            while len(self.documents)>2048:self.documents.popitem(last=False)
        return result


_stores=WeakKeyDictionary();_lock=RLock()


def resources_for(store):
    if store is None:
        return Resources()
    with _lock:
        try:
            if store not in _stores:
                _stores[store] = Resources()
            return _stores[store]
        except TypeError:
            return Resources()
