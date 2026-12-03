/* One page = one volatile study session. Never store the token in browser storage. */
(() => {
  'use strict';
  const nativeFetch = window.fetch.bind(window);
  let token = null, starting = null, ended = false;
  async function start() {
    if (ended) throw Error('評価は終了しました');
    if (!starting) starting = nativeFetch('/api/session/start', {method:'POST', headers:{'X-Study-Start':'1'}, cache:'no-store'})
      .then(async r => {
        const data = await r.json();
        if (!r.ok) throw Error(data.error || '評価開始に失敗しました');
        token = data.token;
        if (ended) { terminateToken(); throw Error('評価は終了しました'); }
        return token;
      });
    return starting;
  }
  window.fetch = async (input, init={}) => {
    const url = new URL(input instanceof Request ? input.url : String(input), location.href);
    if (url.origin !== location.origin || !url.pathname.startsWith('/api/')) return nativeFetch(input,init);
    const session = await start();
    if (ended) throw Error('評価は終了しました');
    const headers = new Headers(init.headers || (input instanceof Request ? input.headers : undefined));
    headers.set('X-Study-Session',session);
    const response = await nativeFetch(input,{...init,headers,cache:'no-store'});
    if (response.status===410) {
      ended=true;
      alert('評価セッションが終了しました。ページを再読み込みすると初期状態から開始できます。');
    }
    return response;
  };
  function terminateToken() {
    if (!token) return;
    const body=JSON.stringify({token});
    token=null;
    if (!navigator.sendBeacon('/api/session/end', new Blob([body],{type:'application/json'}))) {
      nativeFetch('/api/session/end',{method:'POST',headers:{'Content-Type':'application/json'},body,keepalive:true}).catch(()=>{});
    }
  }
  window.addEventListener('pagehide',()=>{ended=true;terminateToken();});
  window.addEventListener('pageshow',e=>{if(e.persisted) location.reload();});
  document.addEventListener('DOMContentLoaded',()=>{
    const notice=document.createElement('div');
    notice.style.cssText='margin-bottom:10px;padding:10px;border:1px solid #475569;border-radius:8px;font-size:12px;color:#cbd5e1;display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap';
    const text=document.createElement('span');
    text.textContent='利用者評価用｜架空の内容だけ入力してください。終了・再読み込みで追加したメモと関係は初期化されます。15分操作なしでも終了します。';
    const button=document.createElement('button');button.type='button';button.textContent='評価を終了する';
    button.style.cssText='padding:7px 12px;background:#334155;border-radius:6px;color:white;white-space:nowrap';
    button.onclick=async()=>{
      if(!confirm('追加したメモ・関係を破棄して評価を終了しますか？'))return;
      ended=true;button.disabled=true;
      const current=token;token=null;
      try {
        if(current){const r=await nativeFetch('/api/session/end',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({token:current}),keepalive:true});if(!r.ok)throw Error('end failed');}
        document.body.replaceChildren(Object.assign(document.createElement('p'),{textContent:'評価を終了しました。別途案内されたGoogleフォームに回答してください。'}));
      } catch(e){token=current;terminateToken();document.body.replaceChildren(Object.assign(document.createElement('p'),{textContent:'終了通信を確認できませんでした。画面を閉じてください。一時データは有効期限で破棄されます。'}));}
    };
    notice.append(text,button);document.querySelector('header').after(notice);
  });
})();
