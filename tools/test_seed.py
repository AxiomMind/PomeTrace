"""离线模拟接口。覆盖重复运行、已关闭任务、分页和同名 PR。"""
from seed_issues import tickets, seed
import contextlib
import io

def main():
    items=list(tickets())
    rows=[{'title':items[0][2],'state':'closed'},{'title':items[1][2],'pull_request':{}},
          {'title':'已改名','body':items[2][1]}]+[{'title':'other'}]*98
    sent=[]
    def fake(route, payload=None):
        if route.startswith('/assignees/'):
            return
        if payload is None:
            n=int(route.split('=')[-1])-1
            return rows[n*100:n*100+100]
        rows.append(payload)
        sent.append(payload['title'])
        return {'html_url':'offline'}
    with contextlib.redirect_stdout(io.StringIO()):
        seed(items,fake)
        seed(items,fake)
    assert len(items)==12 and len(sent)==len(set(sent))==10 and items[1][2] in sent
    print('OK: 12 tasks; offline pagination, rerun and closed issue tests passed')

if __name__=='__main__':
    main()
