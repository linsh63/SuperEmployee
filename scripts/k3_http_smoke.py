"""Offline full-stack smoke: real API/Worker/Vite, deterministic injected models.

Run with --frontend-dir /path/to/super-employee/frontend. Temporary data and logs
are isolated; all services are stopped on exit. Never uses provider credentials.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tests'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frontend-dir',type=Path,required=True)
    args=parser.parse_args()
    for key in list(os.environ):
        if key.endswith('_API_KEY') or key=='FEISHU_APP_SECRET':os.environ.pop(key,None)
    for key in ('HARNESS_OPERATING_MEMORY_AUTO_EXTRACT','HARNESS_CHAT_MEMORY_CONTEXT','HARNESS_GOVERNANCE_RAG',
                'HARNESS_BOT_AUTOMATION_ENABLED','HARNESS_LIVE_DOC_AUTO_ENABLED'):os.environ[key]='0'
    os.environ['HARNESS_WRITE_ADMISSION_MODE']='baseline'
    os.environ['HARNESS_RERANK_PROVIDER']='none'
    original=socket.socket.connect
    def guard(sock,address):
        if isinstance(address,tuple) and address[0] not in ('127.0.0.1','localhost','::1'):
            raise AssertionError('Smoke forbids external network')
        return original(sock,address)
    socket.socket.connect=guard
    import uvicorn
    from harness.backend import create_app
    from harness.backend.__main__ import BackgroundWorker
    from test_operating_memory import OperatingMemoryFixtureModel,DeterministicEmbedder

    class SmokeModel(OperatingMemoryFixtureModel):
        name='k3-http-offline-fixture'
        def complete_json(self,task,prompt,payload,**kwargs):
            if task=='compile_space_revision':
                return {'summary':'同步已批准变更','proposed_content':payload['original_content'].replace('7天','14天').replace('400元','800元'),
                        'applied_edge_ids':[u['edge_id'] for u in payload['updates']]},{}
            if task=='assess_write':return {'claims':[]},{}
            if task=='extract_operating_memory':
                text=payload['content']
                for subject,relation,old,new,unit in (('档案保留','retention','7','14','天'),('采购额度','threshold','400','800','元')):
                    for value in (old,new):
                        quote=subject+value+unit+'。'
                        if quote in text:
                            return {'assertions':[{'subject':subject,'relation':relation,'value':value+unit,'quote':quote}], 'role_memories':[]},{}
                return {'assertions':[],'role_memories':[]},{}
            if task=='respond':return {'status':'insufficient_evidence','answer':'现有证据不足。','citation_ids':[]},{}
            return super().complete_json(task,prompt,payload,**kwargs)

    def port():
        with socket.socket() as sock:sock.bind(('127.0.0.1',0));return sock.getsockname()[1]
    api_port,vite_port=port(),port()
    with TemporaryDirectory(prefix='k3-http-smoke-') as tmp:
        app=create_app(Path(tmp)/'data',qa_model=SmokeModel(),embedder=DeterministicEmbedder(),rate_limit=10000)
        worker=BackgroundWorker(app.state.store,app.state.qa)
        stop=threading.Event();failures=[]
        def work():
            try:
                while not stop.is_set():
                    if not worker.process_next():stop.wait(.05)
            except BaseException as error:
                failures.append(repr(error));stop.set()
        server=uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=api_port,log_level='error',access_log=False))
        api_thread=threading.Thread(target=server.run);worker_thread=threading.Thread(target=work)
        api_thread.start();worker_thread.start();vite=None
        try:
            env={**os.environ,'VITE_DATA_MODE':'api','VITE_CHAT_MODE':'','VITE_API_PROXY_TARGET':f'http://127.0.0.1:{api_port}',
                 'NO_PROXY':'127.0.0.1,localhost','no_proxy':'127.0.0.1,localhost'}
            with (Path(tmp)/'vite.log').open('w') as log:
                vite=subprocess.Popen(['node','node_modules/vite/bin/vite.js','--host','127.0.0.1','--port',str(vite_port),'--strictPort'],
                                      cwd=args.frontend_dir,env=env,stdout=log,stderr=subprocess.STDOUT)
                opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
                for _ in range(150):
                    if failures:raise RuntimeError('Worker failed: '+str(failures))
                    try:
                        with opener.open(f'http://127.0.0.1:{api_port}/healthz',timeout=.5) as health:
                            if health.status!=200:continue
                        with opener.open(f'http://127.0.0.1:{vite_port}/',timeout=.5) as response:
                            if response.status==200:break
                    except Exception:time.sleep(.1)
                # Browser and CLI use the very same /api/v1 proxy origin.
                env['K3_SMOKE_URL']=f'http://127.0.0.1:{vite_port}'
                result=subprocess.run(['node','scripts/check-governance-http.mjs'],cwd=args.frontend_dir,env=env,
                                      text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=120)
                print(result.stdout,flush=True)
                if failures:print('Worker failures:',failures,flush=True)
                if result.returncode or failures:raise RuntimeError('HTTP smoke failed')
        finally:
            stop.set();worker_thread.join(timeout=10)
            server.should_exit=True;api_thread.join(timeout=10)
            if vite is not None:
                vite.terminate()
                try:vite.wait(timeout=10)
                except subprocess.TimeoutExpired:vite.kill();vite.wait()
    return 0


if __name__=='__main__':raise SystemExit(main())
