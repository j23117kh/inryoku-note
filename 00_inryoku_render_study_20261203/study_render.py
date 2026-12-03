"""Entry point ONLY for the separate Render study (optional access code)."""
import asyncio
import base64
import binascii
import json
import os
import secrets
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path
from urllib.parse import urlsplit

from starlette.requests import Request
from starlette.responses import JSONResponse
from src.study_memory import Session, active_session

ROOT = Path(__file__).resolve().parent
# Fix search conditions and disable the old read-only AB mode before app import.
os.environ.update(THESIS_STUDY_SEARCH_LOCK='0', THESIS_STUDY_DATA_FILE='',
                  INRYOKU_THREECLASS='1', EMBED_MODEL='gemini-embedding-2',
                  EMBED_DIM='256', EMBED_STYLE='documented', EMBED_CACHE_ONLY='0',
                  EMBED_CACHE_DOCUMENTS='0', AUTO_RELATION_SUGGEST_ENABLED='1',
                  GEMMA_RELATION_MODEL='gemma-4-26b-a4b-it')
from src.main import app as engine

ACCESS = os.environ.get('STUDY_ACCESS_CODE', '')
if ACCESS and len(ACCESS) < 16:
    raise RuntimeError('Set STUDY_ACCESS_CODE to at least 16 characters')
if not os.getenv('GEMINI_API_KEY', '').strip():
    raise RuntimeError('Set GEMINI_API_KEY')
SEED = json.loads((ROOT/'data/study_seed.json').read_text(encoding='utf-8'))
if len(SEED) != 48 or len({m['id'] for m in SEED}) != 48 or any(len(m.get('vector', [])) != 256 for m in SEED):
    raise RuntimeError('Invalid frozen seed')
IDLE = 15*60
LIFETIME = 2*60*60
MAX_SESSIONS = 12
MAX_BODY = 16384
MAX_STARTS = 100
MAX_POSTS = 3000
sessions = {}
budget = Counter()
ALLOWED_POSTS = {'/api/save', '/api/delete', '/api/confirm', '/api/revert',
                 '/api/thought-links', '/api/thought-links/remove',
                 '/api/integrated-search', '/api/proposal-search',
                 '/api/auto-relation-suggest'}
ALLOWED_GETS = {'/api/memos','/api/thought-graph'}


def purge():
    now = time.monotonic()
    for token, state in list(sessions.items()):
        if now-state.touched >= IDLE or now-state.started >= LIFETIME:
            sessions.pop(token, None)


def authorized(request):
    if not ACCESS:
        return True
    try:
        scheme, encoded = request.headers.get('authorization','').split(' ',1)
        if scheme.lower() != 'basic':
            return False
        username, password = base64.b64decode(encoded,validate=True).split(b':',1)
        return secrets.compare_digest(username,b'study') and secrets.compare_digest(password,ACCESS.encode())
    except (ValueError, binascii.Error):
        return False


def same_origin(request):
    origin = request.headers.get('origin')
    if not origin:
        return True  # non-browser clients still need an opaque session token for session APIs
    try:
        p = urlsplit(origin)
        expected = os.getenv('RENDER_EXTERNAL_HOSTNAME') or request.headers.get('host','')
        return p.netloc.lower() == expected.lower() and p.scheme in ('https','http') and (not os.getenv('RENDER') or p.scheme == 'https')
    except ValueError:
        return False


async def sweep():
    while True:
        await asyncio.sleep(30)
        purge()


@engine.on_event('startup')
async def start_sweep():
    engine.state.study_sweeper = asyncio.create_task(sweep())


@engine.on_event('shutdown')
async def stop_sweep():
    engine.state.study_sweeper.cancel()
    sessions.clear()


class StudyGuard:
    def __init__(self, inner):
        self.inner = inner

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.inner(scope,receive,send)
        request = Request(scope,receive)
        path, method = request.url.path, request.method

        async def no_store(message):
            if message['type'] == 'http.response.start':
                headers = [(k,v) for k,v in message.get('headers',[]) if k.lower() not in (b'cache-control',b'referrer-policy',b'x-frame-options')]
                headers.extend([(b'cache-control',b'no-store'),(b'referrer-policy',b'no-referrer'),(b'x-frame-options',b'DENY')])
                message['headers'] = headers
            await send(message)

        async def reply(code, data, headers=None):
            await JSONResponse(data,status_code=code,headers=headers)(scope,receive,no_store)

        if path == '/health' and method == 'GET':
            return await reply(200, {'status':'ok'})
        if not authorized(request):
            return await reply(401,{'error':'評価用アクセスコードが必要です'}, {'WWW-Authenticate':'Basic realm="Inryoku Study", charset="UTF-8"'})
        if method == 'POST' and not same_origin(request):
            return await reply(403,{'error':'Invalid origin'})
        if path == '/' and method == 'GET' or path.startswith('/static/') and method == 'GET':
            return await self.inner(scope,receive,no_store)
        if not path.startswith('/api/'):
            return await reply(404,{'error':'Not found'})
        purge()
        if path == '/api/session/start' and method == 'POST':
            if request.headers.get('x-study-start') != '1':
                return await reply(403,{'error':'Session start header required'})
            if len(sessions) >= MAX_SESSIONS or budget['starts'] >= MAX_STARTS:
                return await reply(429,{'error':'評価環境の利用上限です。担当者に連絡してください。'})
            token=secrets.token_urlsafe(32)
            sessions[token]=Session(deepcopy(SEED))
            budget['starts']+=1
            return await reply(200,{'token':token,'idle_seconds':IDLE})

        # All API POST bodies are bounded before reaching the original app.
        raw = b''
        if method == 'POST':
            async for chunk in request.stream():
                raw += chunk
                if len(raw)>MAX_BODY:
                    return await reply(413,{'error':'入力が長すぎます'})
            try:
                body=json.loads(raw or b'{}')
                if not isinstance(body,dict):
                    raise ValueError('object required')
            except (ValueError,UnicodeError):
                return await reply(400,{'error':'Invalid JSON'})
        if path == '/api/session/end' and method == 'POST':
            token=body.get('token')
            if isinstance(token,str):
                sessions.pop(token,None)
            return await reply(200,{'status':'ended'})
        if not (method=='POST' and path in ALLOWED_POSTS or method=='GET' and (path in ALLOWED_GETS or path.startswith(('/api/search-paths/','/api/lineage/')))):
            return await reply(403,{'error':'利用者評価では使用しないAPIです'})
        token=request.headers.get('x-study-session','')
        state=sessions.get(token)
        if state is None:
            return await reply(410,{'error':'評価セッションが終了しました。ページを再読み込みしてください。'})
        async with state.lock:
            if sessions.get(token) is not state:
                return await reply(410,{'error':'評価セッション終了'})
            state.touched=time.monotonic()
            if method=='POST':
                group = ('search' if path in {'/api/integrated-search','/api/proposal-search'} else 'save' if path=='/api/save' else 'classify' if path=='/api/auto-relation-suggest' else 'other')
                limit={'search':180,'save':25,'classify':25,'other':100}[group]
                if state.counts.get(group,0)>=limit or budget['posts']>=MAX_POSTS:
                    return await reply(429,{'error':'利用上限です。担当者に連絡してください。'})
                if path=='/api/save' and (not isinstance(body.get('content'),str) or len(body['content'])>3000 or not isinstance(body.get('title',''),str) or len(body.get('title',''))>200):
                    return await reply(400,{'error':'本文3000文字、タイトル200文字以内で入力してください'})
                state.counts[group]=state.counts.get(group,0)+1
                budget['posts']+=1
            reset=active_session.set(state)
            delivered=False
            async def replay():
                nonlocal delivered
                if method=='POST' and not delivered:
                    delivered=True
                    return {'type':'http.request','body':raw,'more_body':False}
                return await receive()
            try:
                await self.inner(scope,replay,no_store)
            finally:
                active_session.reset(reset)
                state.touched=time.monotonic()


app=StudyGuard(engine)
