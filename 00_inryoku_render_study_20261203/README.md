# 引力ノート 利用者評価・Render公開専用版（2026-12-03）

通常版 `00_卒研_最終整理版_20261203` とは別フォルダ・別GitHubリポジトリ/ブランチ・別Render Web Serviceとして運用する。元ファイルを上書きしない。アンケートは外部のGoogleフォームで行う。

## 1. 現行版との差分

- 現行の3列画面（提供された `index(6).html`）を採用。評価終了ボタン・案内・セッション通信を追加。旧A/B評価の固定推定関係表示を無効化。質問検索の旧方式を非表示。
- 既存の48件の `study_ab_documented_48.json` を、そのまま初期データ `data/study_seed.json` としてコピー（保存済み思考関係33件）。使用するデータセットは研究者が評価開始前に確定する。既存の関係は残し、参加者による操作だけを破棄する。
- `study_render.py`：認証・セッション・期限・リクエスト制限・APIの許可範囲。`src/study_memory.py`：参加者専用メモリ。`static/study_session.js`：ページごとのトークンと終了通信。
- `src/data_manager.py`：参加者専用メモリへ読み書き。`src/embedding_cache.py`：参加者専用のベクトルキャッシュ。`src/auto_relation_suggestion.py`：評価版の認証下でのみ関係分類APIを外部利用可能にし、キャッシュも参加者別に変更。`src/memo_analyzer.py`：不正な日付のログから値を除外しただけ。
- `src/integrated_search.py`、`src/intent_search.py`、`src/threeclass.py`、`src/proposal_b_routes.py`、その他のランキング計算は元版と同一。検索は最新 `proposed_threeclass_typed_time`、gemini-embedding-2、256次元、documentedに固定。関係推定のモデルと候補選定は従来どおり。`main.py`は変更なし。通常の承認操作で関係が保存されるが評価セッション内に限定。
- 850問評価データ・原本・通常版データ・従来の利用者評価の静的ページは公開パッケージに含めない。利用者評価専用であり卒研原本の代替ではない。

## 2. Renderに公開

1. このフォルダの中身を新しい非公開GitHubリポジトリのルートに登録する（`.env`、APIキーを含めない）。
2. Renderで New → Web Service → このリポジトリを選択。
3. Runtime: Python。Build Command: `pip install -r requirements.txt`。
4. Start Command: `uvicorn study_render:app --host 0.0.0.0 --port $PORT --workers 1 --no-access-log`。**`src.main:app` で起動しないこと**。インスタンス数も1に固定。
5. Environment Variables: `GEMINI_API_KEY`（自分のキー）、`STUDY_ACCESS_CODE`（16文字以上の十分ランダムな共通パスワード）、`TZ=Asia/Tokyo`、`PYTHON_VERSION=3.12.10`。Pythonバージョンの利用可否はデプロイ時に確認。APIキーは参加者に共有しない。
6. Health Check Path: `/health`。Persistent Diskは追加しない。
7. デプロイ後のHTTPS URLを開き、Basic認証のユーザー名 `study`、パスワードは設定したアクセスコードを入力。

公式手順: https://render.com/docs/deploy-fastapi 、https://render.com/docs/web-services 、https://render.com/docs/free 。無料サービスは15分間無通信で停止する場合がある。仕様は公開時に再確認する。評価中の再起動やデプロイはセッションを失わせるため行わない。

## 3. 終了と利用制限

- 1ページごとにランダムなセッショントークンを発行（URLやlocalStorageに入れない）。サーバーではメモ・関係・分類結果・ベクトルキャッシュをセッション別のメモリで管理。参加者操作をJSON/SQLiteに書き込まない。
- 「評価を終了する」で破棄。タブを閉じる/再読み込みで終了通知を送るが、通信断やブラウザー強制終了では届かないことがある。その場合、最後のAPI操作から15分＋掃除間隔最大30秒、または開始から2時間で破棄。処理中のデータはその処理の終了まで一時的に残り得る。再訪時は新しいセッション。サーバー再起動でも消える。Google側のデータ保持は制御できないので架空のメモだけ入力する。
- 評価用アクセスコードは参加者のみに配布。暫定の上限：同時12セッション、開始100回/プロセス、検索180回・保存25回・分類25回・その他POST100回/セッション、全POST3000回/プロセス。上限に達したら担当者に連絡。プロセス再起動で上限カウンタがリセットされる。恒久的な費用上限・一般公開向けの個別認証ではない。APIプロバイダー側の利用枠・請求も確認。参加人数に合わせて担当者が値を決定する。複数ワーカー・複数インスタンスでは使わない。

## 4. 公開前の確認

ローカルでは PowerShellで `$env:STUDY_ACCESS_CODE = '任意の16文字以上のパスワード'`、`$env:GEMINI_API_KEY = '自分のキー'` を設定し、`python -B -m uvicorn study_render:app --host 127.0.0.1 --port 8001 --workers 1 --no-access-log`。テストは別環境で `pip install pytest httpx` → `python -B -m pytest -q tests`。テスト内のAPIキーはダミーであり、本番設定ではない。

実際に2つのブラウザープロファイルで初期メモ48件を確認し、Aだけでメモ保存、Gemma 4候補・承認、質問検索・関係図を試す。Bに反映されないこと、Aを終了/再読み込みした後もBに影響がないこと、Aの再訪で追加したメモ・関係が消えることを確認。APIエラーや関係候補なしは区別する。評価終了後は別途Googleフォームを案内する。

検証済み: 5件のオフラインAPIテスト（認証、セッション分離、模擬モデルで保存・分類・承認・削除、グラフ、検索順位とスコア、終了・期限、キャッシュ分離、制限、初期JSONのハッシュ不変）。未検証: Render実デプロイ、実Gemma/Gemini API、実ブラウザー全機能、負荷試験。評価前に実機確認必須。
