"""Private OpenAI-compatible transport for the existing GPU embedder; no new model code."""

from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json
from threading import Thread


class EmbeddingGateway:
    def __init__(self,embedder,port):
        self.embedder=embedder
        self.calls=0
        owner=self
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args): pass
            def do_POST(self):
                try:
                    if self.path!='/v1/embeddings': raise ValueError('route')
                    length=int(self.headers.get('Content-Length','0'))
                    if not 0<length<=4000000: raise ValueError('size')
                    body=json.loads(self.rfile.read(length))
                    texts=body['input']
                    if isinstance(texts,str): texts=[texts]
                    if not isinstance(texts,list) or not texts or len(texts)>2048 or not all(isinstance(t,str) for t in texts):
                        raise ValueError('input')
                    vectors=owner.embedder.embed(texts)
                    owner.calls+=1
                    data=json.dumps({'object':'list','model':owner.embedder.name,
                        'data':[{'object':'embedding','index':i,'embedding':vector} for i,vector in enumerate(vectors)]}).encode()
                    self.send_response(200)
                except Exception:
                    data=b'{"error":{"message":"Invalid local embedding request"}}'
                    self.send_response(400)
                self.send_header('Content-Type','application/json')
                self.send_header('Content-Length',str(len(data)))
                self.end_headers()
                self.wfile.write(data)
        self.server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
        self.thread=Thread(target=self.server.serve_forever,daemon=True)

    def start(self):
        self.thread.start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
