"""Try project memory through authenticated HTTP; no direct database or SDK bypass."""

import argparse
from getpass import getpass
import json
import os

import httpx


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8000')
    parser.add_argument('--email')
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('remember','status','forget','retry'):
        command = commands.add_parser(name)
        command.add_argument('source_id')
    recall = commands.add_parser('recall')
    recall.add_argument('project_id')
    recall.add_argument('query')
    recall.add_argument('--channel', choices=('knowledge','all','decisions','pending_changes','discussion'),
                        default='knowledge')
    args = parser.parse_args(argv)
    token = os.environ.get('SUPEREMPLOYEE_TOKEN')
    owns_token = not bool(token)
    with httpx.Client(base_url=args.url.rstrip('/') + '/api/v1', timeout=180) as client:
        try:
            if not token:
                email = args.email or input('Account email: ').strip()
                response = client.post('/auth/login', json={'email': email, 'password': getpass('Password: ')})
                response.raise_for_status()
                token = response.json()['access_token']
            client.headers['Authorization'] = 'Bearer ' + token
            if args.command == 'recall':
                response = client.post('/projects/' + args.project_id + '/memory/recall',
                                       json={'query': args.query, 'channel': args.channel})
            else:
                path = '/sources/' + args.source_id + '/memory'
                if args.command == 'status':
                    response = client.get(path)
                elif args.command == 'forget':
                    response = client.delete(path)
                else:
                    response = client.post(path + ('/retry' if args.command == 'retry' else ''))
            response.raise_for_status()
            # Terminal control sequences in recalled source data must not execute.
            print(json.dumps(response.json(), ensure_ascii=True, indent=2))
            return 0
        except httpx.HTTPStatusError as error:
            print('Memory request failed: HTTP ' + str(error.response.status_code))
            return 1
        except httpx.HTTPError:
            print('Memory service unreachable or request timed out')
            return 1
        finally:
            if owns_token and token:
                try:
                    client.post('/auth/logout')
                except httpx.HTTPError:
                    pass


if __name__ == '__main__':
    raise SystemExit(main())
