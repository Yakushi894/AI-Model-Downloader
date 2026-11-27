# AI-Model-Downloader

Hugging Face などのモデルファイルを、**WebブラウザからURLを貼るだけ**で
Synology NAS にダウンロードするコンテナです。

- DLはコンテナ側で実行されるので、**ブラウザ/セッションを閉じても続行**します
- 進捗・速度・残り時間を WebGUI でリアルタイム表示（1秒更新）
- 中断・再起動しても **途中（.part）から再開** します
- Hugging Face のリポジトリURLを貼ると、リポジトリ内の全ファイルを自動展開します
- Python標準ライブラリのみで動作する軽量設計

## フォルダ割り当て（2つだけ）

| コンテナ側 | 役割 | ホスト側の例 |
|---|---|---|
| `/work` | 管理DB・設定・一時キャッシュ(.part) | `/volume1/docker/ai-model-downloader/work` |
| `/downloads` | 完成したモデルの保存先（指定フォルダ） | `/volume1/models` など好きな場所 |

## Synology Container Manager での使い方

1. このリポジトリの `docker-compose.yml` をダウンロードし、
   `/downloads` の左側を保存したいフォルダに書き換える
2. Container Manager → プロジェクト → 作成 → docker-compose.yml を指定して取り込む
3. ブラウザで `http://<NASのIP>:18081` を開く
4. URLを貼って「ダウンロード開始」

ポートを変えたい場合は compose の `18081:8080` の左側を変更してください。

## 対応URL

- `https://huggingface.co/<作者>/<モデル>` … リポジトリ全ファイル
- `https://huggingface.co/<作者>/<モデル>/resolve/main/<ファイル>` … 単一ファイル
- `https://huggingface.co/datasets/<作者>/<データセット>` … データセット全ファイル
- その他の直接ダウンロードURL（ファイル名はURLから自動判定）

保存先は `/downloads/<モデル名>/<ファイル>` の形になります
（画面の「保存先サブフォルダ」で変更可）。

## 設定（WebGUI内）

- **HFトークン**: gated（認証が必要な）モデル用。`/work` 内に保存されます
- **同時ダウンロード数**: 1〜4（デフォルト2）
- **最大DL速度**: 全ジョブ合算の上限を MB/s で指定（0 = 無制限）。
  家族がネットを使う時間帯の帯域を空けたいときに
- **DLできる時間帯**: 曜日と開始〜終了時刻を指定（日をまたぐ指定OK、
  例: 平日だけ 23:00〜06:00）。時間帯の外では自動で待機し、
  時間帯に入ると途中から自動再開します。時刻は日本時間（TZ=Asia/Tokyo）です

## 注意

- WebGUIに認証はありません。家庭内LANでの利用を前提にしています。
  外部公開する場合はリバースプロキシ側で認証をかけてください。
- 一覧から「削除」しても、完成済みのファイルは保存先に残ります
  （.part とジョブ情報だけ消えます）。

## 開発

```bash
docker build -t yuichi894/ai-model-downloader .
docker compose up -d
```
