"""Offline tests, no Google calls, no participant data on disk."""
import os
import hashlib
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

os.environ['STUDY_ACCESS_CODE']='test-only-123456789'
os.environ['GEMINI_API_KEY']='test-only-not-a-real-key'
import study_render as s
from src import main, proposal_b_routes, auto_relation_suggestion as rel, embedding_cache
from src.study_memory import current_session
from src.integrated_search import integrated_search

AUTH=('study','test-only-123456789')

@pytest.fixture
def c():
    s.sessions.clear(); s.budget.clear()
    with TestClient(s.app) as client:
        yield client


def begin(c):
    r=c.post('/api/session/start',auth=AUTH,headers={'X-Study-Start':'1'})
    assert r.status_code==200,r.text
    return {'X-Study-Session':r.json()['token']}


def get(c,h,path='/api/memos'):
    r=c.get(path,auth=AUTH,headers=h); assert r.status_code==200,r.text
    return r.json()


def post(c,h,path,body):
    r=c.post(path,auth=AUTH,headers=h,json=body);assert r.status_code==200,r.text
    return r.json()


def test_auth_and_legacy_api(c):
    assert c.get('/health').status_code==200
    assert c.get('/').status_code==401
    assert c.get('/static/index.html').status_code==401
    assert c.post('/api/session/start',auth=AUTH).status_code==403
    assert c.get('/api/memos',auth=AUTH).status_code==410
    h=begin(c)
    assert c.get('/',auth=AUTH).status_code==200
    assert c.post('/api/experiment-search',auth=AUTH,headers=h,json={}).status_code==403
    assert c.post('/api/session/end',auth=AUTH,headers={'Origin':'https://evil.example'},json={'token':h['X-Study-Session']}).status_code==403
    assert len(get(c,h))==48


def test_participant_isolation_and_prediction(c,monkeypatch):
    before=hashlib.sha256((s.ROOT/'data/study_seed.json').read_bytes()).hexdigest()
    h1,h2=begin(c),begin(c)
    old=get(c,h1)
    assert old==get(c,h2)
    parent=s.SEED[0]
    v=np.array(parent['vector'])
    monkeypatch.setattr(main,'get_vector',lambda *a,**k:v)
    monkeypatch.setattr(main,'analyze_memo',lambda *a,**k:('2026-12-10',[]))
    class Fake:
        def __init__(self,**kwargs): pass
        def classify(self,parent,child):
            return {'relation':'development','confidence':.9,'reason':'offline test'}
    monkeypatch.setattr(rel,'GeminiRelationClassifier',Fake)
    saved=post(c,h1,'/api/save',{'title':'仮メモ','content':'講演会の会場の案を具体化するテスト'})
    assert saved['status']=='success';mid=saved['id']
    assert len(get(c,h1))==49 and get(c,h2)==old
    r=post(c,h1,'/api/auto-relation-suggest',{'memo_id':mid})
    assert r['candidates']; cand=r['candidates'][0]
    assert c.post('/api/auto-relation-suggest',auth=AUTH,headers=h2,json={'memo_id':mid}).status_code==404
    r=post(c,h1,'/api/thought-links',{'parent_id':cand['parent_id'],'child_id':mid,'relation':cand['relation']})
    assert r['status']=='success'
    assert next(x for x in get(c,h1) if x['id']==mid)['thought_links']
    assert get(c,h2)==old
    graph=get(c,h1,'/api/thought-graph'); assert any(x['id']==mid for x in graph['nodes'])
    assert not any(x['id']==mid for x in get(c,h2,'/api/thought-graph')['nodes'])
    assert post(c,h1,'/api/delete',{'id':mid})['status']=='success'
    assert len(get(c,h1))==48
    assert post(c,h1,'/api/session/end',{'token':h1['X-Study-Session']})['status']=='ended'
    assert h1['X-Study-Session'] not in s.sessions
    assert c.get('/api/memos',auth=AUTH,headers=h1).status_code==410
    assert get(c,begin(c))==old==get(c,h2)
    assert hashlib.sha256((s.ROOT/'data/study_seed.json').read_bytes()).hexdigest()==before
    assert not list(s.ROOT.rglob('*.sqlite3'))


def test_search_uses_current_ranker(c,monkeypatch):
    h=begin(c); v=np.array(s.SEED[0]['vector']);query='現在の講演会の会場は？'
    monkeypatch.setattr(main,'get_vector',lambda *a,**k:v)
    monkeypatch.setattr(proposal_b_routes,'get_vector',lambda *a,**k:v)
    expected=integrated_search(query,memos=deepcopy(s.SEED),query_vector=v,revision_stale=True,top_k=10,threshold=.3,temporal_threeclass=True)
    for path in ['/api/integrated-search','/api/proposal-search']:
        r=post(c,h,path,{'text':query});assert r['mode']=='proposed_threeclass_typed_time'
        assert [(x['id'],x.get('score')) for x in r['results']]==[(x['id'],x.get('score')) for x in expected['results']]


def test_expiry_and_cache(c):
    h=begin(c); h2=begin(c)
    a=s.sessions[h['X-Study-Session']]; b=s.sessions[h2['X-Study-Session']]
    v=np.ones(256); token=s.active_session.set(a)
    try:
        assert embedding_cache.write('test',v,256)
        assert embedding_cache.read('test',256) is not None
    finally:s.active_session.reset(token)
    token=s.active_session.set(b)
    try: assert embedding_cache.read('test',256) is None
    finally:s.active_session.reset(token)
    a.touched=time.monotonic()-s.IDLE-1
    assert c.get('/api/memos',auth=AUTH,headers=h).status_code==410
    assert h['X-Study-Session'] not in s.sessions
    assert len(get(c,h2))==48
    b.started=time.monotonic()-s.LIFETIME-1
    assert c.get('/api/memos',auth=AUTH,headers=h2).status_code==410


def test_limits(c):
    h=begin(c)
    assert c.post('/api/save',auth=AUTH,headers=h,json={'content':'x'*3001}).status_code==400
    assert c.post('/api/save',auth=AUTH,headers=h,json={'content':'x'*20000}).status_code==413
    s.sessions[h['X-Study-Session']].counts['save']=25
    assert c.post('/api/save',auth=AUTH,headers=h,json={'content':'x'}).status_code==429
