"""首次创建主分支或手动确认工作流时创建任务。本地仅离线预览。"""
import json
import os
import re
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parents[1]


def tickets():
    for wave in '123':
        for role in 'ABCD':
            code = role + wave
            path = ROOT / 'issues' / (code + '.md')
            first, body = path.read_text(encoding='utf-8').split('\n', 1)
            assert first.startswith(f'# [{code}] ')
            user = os.getenv('MEMBER_' + role, '').strip().lstrip('@')
            if user and not re.fullmatch('[a-zA-Z0-9-]{1,39}',user):
                raise ValueError(f'成员 {role} 用户名格式不正确')
            marker = '<!-- pometrace:' + code + ' -->'
            yield code, marker, first[2:], body.strip() + '\n\n' + marker, user


def api(route, payload=None):
    req = Request('https://api.github.com/repos/' + os.environ['GITHUB_REPOSITORY'] + route,
                  data=None if payload is None else json.dumps(payload).encode(),
                  headers={'Accept':'application/vnd.github+json','Content-Type':'application/json',
                           'Authorization':'Bearer ' + os.environ['GH_TOKEN']})
    try:
        with urlopen(req,timeout=30) as r:
            return json.load(r) if r.status != 204 else None
    except HTTPError as err:
        raise RuntimeError(f'GitHub 返回 {err.code}。请检查 Issues 是否启用、写权限和成员是否已接受邀请。') from err


def seed(items, request):
    seen=set()
    page=1
    while True:
        response=request(f'/issues?state=all&per_page=100&page={page}')
        for issue in response:
            if 'pull_request' in issue:
                continue
            for code,marker,*_ in items:
                if marker in (issue.get('body') or '') or issue['title'].startswith('['+code+']'):
                    seen.add(code)
        if len(response)<100:
            break
        page+=1
    users=sorted(set(t[4] for t in items if t[0] not in seen and t[4]))
    for user in users:
        print('检查可分配成员',user)
        request('/assignees/'+user)
    for code,marker,title,body,user in items:
        if code in seen:
            print('保留已有任务',code)
            continue
        payload={'title':title,'body':body}
        if user:
            payload['assignees']=[user]
        new=request('/issues',payload)
        print('创建',code,new['html_url'])
        if user and user.lower() not in [a['login'].lower() for a in new.get('assignees',[])]:
            print('::warning::请手动分配 '+code+' 给 '+user)


if __name__=='__main__':
    items=list(tickets())
    if os.getenv('PUBLISH')=='true' and os.getenv('GITHUB_EVENT_NAME') in ('workflow_dispatch','push') and os.getenv('GITHUB_ACTIONS')=='true':
        seed(items,api)
    else:
        for code,_,title,_,user in items:
            print(title,'→',user or '待分配')
