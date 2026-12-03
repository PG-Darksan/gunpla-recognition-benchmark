# Cloudflare Pages ＋ Cloudflare Access 限定公開セットアップ手順

本リポジトリは **Private リポジトリ** として管理し、**Cloudflare Pages** で静的配信しつつ **Cloudflare Access（Zero Trust・無料枠 50 ユーザーまで）** をエッジ側で強制することで、以下 2 パターンのメールアドレス所有者のみが閲覧できるようにします。

- `hisatasan1@gmail.com`
- `*@terrasky.com`（末尾が `@terrasky.com` のメールアドレス）

エッジ側（認証ゲート通過前）で HTML・JSON・画像のすべてを遮断するため、URL 直打ちやブラウザ開発者ツールでの回避はできません。

---

## 手順 1：Cloudflare Pages に Private リポジトリを接続（約 1 分）

1. [Cloudflare Dashboard](https://dash.cloudflare.com/) にログインし、左メニューから **Workers & Pages** → **Create** → **Pages** → **Connect to Git** を開きます。
2. GitHub アカウント（`PG-Darksan`）を連携し、Private リポジトリ **`gunpla-recognition-benchmark`** を選択します。
3. ビルド設定を以下の通り入力し、**Save and Deploy** をクリックします：
   - **Production branch**: `main`
   - **Framework preset**: `None`
   - **Build command**: （空欄のまま）
   - **Build output directory**: `docs`
4. 数十秒で `https://gunpla-recognition-benchmark.pages.dev`（または自動割当ドメイン）へデプロイされます。

> [!IMPORTANT]
> デプロイ直後はまだアクセス制限がかかっていないため、そのまま続けて手順 2（Access ポリシー有効化）を完了してください。

---

## 手順 2：Cloudflare Access でメールアドレス限定ロックをかける（約 2 分）

### 方法 A：Pages 管理画面からワンクリック作成（最短）
1. 作成した Pages プロジェクトの **Settings** → **General** → **Access policy** で **Enable access policy** をクリックします。
2. 続けて **Manage policies**（Cloudflare Zero Trust ダッシュボードへ遷移）を開き、作成されたアプリケーションの **Policies** タブを編集します。
3. **Rule / Include** を以下の 2 条件に設定し、保存します：
   - Selector: **`Emails`** → Value: `hisatasan1@gmail.com`
   - Selector: **`Emails ending in`** → Value: `@terrasky.com`
   *(※ Cloudflare Access の Include 内に追加した複数条件は OR 評価されるため、「`hisatasan1@gmail.com` または末尾 `@terrasky.com`」のみ許可されます。)*

### 方法 B：Zero Trust ダッシュボードから直接作成（本番・プレビュー両方を保護する場合）
1. [Cloudflare Zero Trust](https://one.dash.cloudflare.com/) → **Access** → **Applications** → **Add an application** → **Self-hosted** を選択します。
2. **Application domain** に以下 2 つを登録します（プレビュー URL 漏れも防止）：
   - `gunpla-recognition-benchmark.pages.dev`
   - `*.gunpla-recognition-benchmark.pages.dev`
3. **Policies** に以下を設定します：
   - **Policy name**: `Allow hisatasan1 & terrasky.com`
   - **Action**: `Allow`
   - **Include**:
     - `Emails` = `hisatasan1@gmail.com`
     - `Emails ending in` = `@terrasky.com`
4. **Authentication / Login methods**:
   - **One-time PIN（初期有効）**: Google Cloud 側で OAuth アプリを作らなくても、指定メールアドレス宛に届く 6 桁コードですぐログインできます。
   - **Google ログインを使いたい場合**: Zero Trust → **Settings** → **Authentication** → **Login methods** → **Add new** → **Google**（または Google Workspace）を追加し、本アプリで有効化してください。

---

## 手順 3：動作確認チェックリスト

- [ ] シークレットウィンドウで公開 URL を開くと Cloudflare Access のログイン画面へリダイレクトされること
- [ ] `docs/data/benchmark_data.json` や `assets/catalog/K001.jpg` へ直接アクセスしても未認証時は 302 リダイレクトされ中身が見えないこと
- [ ] `hisatasan1@gmail.com` または `*@terrasky.com` で認証するとレポート全画面が表示されること
- [ ] 許可対象外のメールアドレス（別の `@gmail.com` 等）ではログインできないこと
