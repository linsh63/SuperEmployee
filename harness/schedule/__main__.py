"""Use Schedule through the normal authenticated backend API."""

import argparse
from getpass import getpass
import json
import os
from pathlib import Path
from uuid import uuid4

from harness.chat_cli import ChatAPI, CLIError


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default=os.environ.get('SUPEREMPLOYEE_API_URL','http://127.0.0.1:8000'))
    parser.add_argument('--email')
    commands=parser.add_subparsers(dest='command',required=True)
    reviews=commands.add_parser('reviews')
    reviews.add_argument('team_id')
    reviews.add_argument('--project')
    reviews.add_argument('--reviewed',action='store_true')
    windows=commands.add_parser('writing-windows')
    windows.add_argument('team_id')
    windows.add_argument('--status',choices=('failed','running','completed'),default='failed')
    windows.add_argument('--project')
    windows.add_argument('--limit',type=int,default=50)
    windows.add_argument('--cursor')
    for name in ('writing-window','writing-window-retry'):
        commands.add_parser(name).add_argument('window_id')
    vote=commands.add_parser('vote')
    vote.add_argument('review_id')
    vote.add_argument('choice',choices=('agree','oppose'))
    vote.add_argument('--request-id')
    for name,key in (('acknowledge','review_id'),('submit','source_id'),('writing-status','source_id'),
                     ('writing-retry','source_id'),('writing-recheck','source_id'),('tasks','team_id'),('runs','task_id')):
        commands.add_parser(name).add_argument(key)
    create=commands.add_parser('create-task')
    create.add_argument('team_id')
    create.add_argument('--file',type=Path,required=True)
    action=commands.add_parser('task-action')
    action.add_argument('task_id')
    action.add_argument('action',choices=('pause','resume','cancel'))
    action.add_argument('--revision',type=int,required=True)
    args=parser.parse_args(argv)
    api=ChatAPI(args.url,token=os.environ.get('SUPEREMPLOYEE_TOKEN'))
    try:
        if not api.token:
            api.login(args.email or input('Account email: ').strip(),getpass('Password: '))
        if args.command=='reviews':
            params={'status':'reviewed' if args.reviewed else 'pending'}
            if args.project:
                params['project_id']=args.project
            result=api.request('GET',f'/teams/{args.team_id}/schedule/reviews',params=params)
        elif args.command=='vote':
            row=api.request('GET',f'/schedule/reviews/{args.review_id}')
            result=api.request('POST',f'/schedule/reviews/{args.review_id}/votes',json={
                'vote':args.choice,'content_digest':row['content_digest'],'request_id':args.request_id or uuid4().hex})
        elif args.command=='acknowledge':
            result=api.request('POST',f'/schedule/reviews/{args.review_id}/acknowledgement')
        elif args.command in {'submit','writing-status','writing-retry','writing-recheck'}:
            method='GET' if args.command=='writing-status' else 'POST'
            path=f'/sources/{args.source_id}/writing'+({'writing-retry':'/retry','writing-recheck':'/recheck'}.get(args.command,''))
            result=api.request(method,path)
        elif args.command=='writing-windows':
            params={'status':args.status,'limit':args.limit}
            if args.project:params['project_id']=args.project
            if args.cursor:params['cursor']=args.cursor
            result=api.request('GET',f'/teams/{args.team_id}/schedule/writing-windows',params=params)
        elif args.command in {'writing-window','writing-window-retry'}:
            retry=args.command=='writing-window-retry'
            result=api.request('POST' if retry else 'GET',f'/schedule/writing-windows/{args.window_id}'+('/retry' if retry else ''))
        elif args.command=='tasks':
            result=api.request('GET',f'/teams/{args.team_id}/schedule/tasks')
        elif args.command=='create-task':
            payload=json.loads(args.file.read_text())
            payload.setdefault('request_id',uuid4().hex)
            result=api.request('POST',f'/teams/{args.team_id}/schedule/tasks',json=payload)
        elif args.command=='runs':
            result=api.request('GET',f'/schedule/tasks/{args.task_id}/runs')
        else:
            result=api.request('POST',f'/schedule/tasks/{args.task_id}/actions',json={
                'action':args.action,'revision':args.revision})
        print(json.dumps(result,ensure_ascii=True,indent=2))
        return 0
    except CLIError as error:
        print('Schedule request failed: '+str(error))
        return 1
    finally:
        if api.owns_token:
            try:
                api.logout()
            except CLIError:
                pass
        api.close()


if __name__=='__main__':
    raise SystemExit(main())
