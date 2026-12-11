# Deploying to Cloud Run

## Concepts in 60 seconds

- **Cloud Run** runs a container image as an HTTPS service. You give it an image. It starts
  *instances* (containers) when requests arrive and stops them when idle. You pay only while
  instances handle requests (plus idle minimums, if you set any).
- **Revision:** every deploy creates an immutable revision (image + config). Traffic goes to
  the latest by default, and you can roll back or split traffic between revisions.
- **Scaling knobs:**
  - `--min-instances 0` scales to zero when idle: cheapest, but the first request after a pause
    pays a *cold start*.
  - `--max-instances` caps how many instances can exist.
  - `--concurrency` is how many simultaneous requests one instance accepts.
- **Artifact Registry** stores Docker images. **Cloud Build** builds an image from your
  Dockerfile on Google's machines, which matters on a Mac: your laptop builds arm64 images
  and Cloud Run needs linux/amd64.
- **Secret Manager** stores the Gemini API key. Cloud Run injects it as an env var at start-up
  (`--set-secrets`), so the key never appears in the image, the repo, or deploy logs.
- **Service account:** the identity the container runs as. We create a dedicated one that
  can read *only* our secret, instead of the broad default compute account.

## Why `max-instances=1` (the in-memory checkpointer trade-off)

LangGraph's `MemorySaver` keeps conversation state (messages, cart, *pending confirmations*)
in the process's RAM. That shapes two settings:

- **max-instances=1:** with 2+ instances, Cloud Run could send `/chat` to instance A and
  the follow-up `/confirm` to instance B. B has never seen that thread, so the confirmation fails
  (409) and the cart "forgets" items. One instance means one memory, so threads stay consistent.
- **min-instances=0** (cost) means that after ~15 idle minutes the instance is shut down and
  **all conversations are lost**. That's acceptable for a demo.

**Costs of this choice:** no horizontal scaling (throughput is capped at one instance ×
`--concurrency 20`), no high availability, and state is lost on every deploy, crash, or
scale-down.

**The production fix** is a shared checkpointer: `langgraph-checkpoint-postgres` on Cloud SQL.
State then lives outside the process, so any instance can serve any thread and both limits go
away (see the main README, "What I'd do in production").

## Prerequisites (one-time, on your Mac)

```bash
brew install --cask google-cloud-sdk     # installs the `gcloud` CLI
gcloud auth login                        # opens a browser; authorizes the CLI as you
gcloud projects create my-recsys-demo    # or use an existing project
# Link a billing account in the console (Cloud Run has a free tier, but billing must be on).
```

## What `deploy.sh` runs, step by step

Run with `STEP=1` to be prompted before every command.

| # | Command | What it does / why |
|---|---|---|
| 0 | `uv run --extra build python -m recsys.build` | Only if `artifacts/` is missing. Builds embeddings + index locally; they're copied into the image. |
| 1 | `gcloud config set project $PROJECT_ID` | Sets the default project for the commands that follow. |
| 2 | `gcloud services enable run cloudbuild artifactregistry secretmanager` | APIs are off by default in new projects. Idempotent. |
| 3 | `gcloud artifacts repositories create recsys --repository-format=docker` | A private Docker registry in your region. Image paths look like `REGION-docker.pkg.dev/PROJECT/recsys/shopping-assistant:TAG`. |
| 4 | `gcloud iam service-accounts create shopping-assistant-sa` | Runtime identity with zero permissions to start. |
| 5 | `gcloud secrets create gemini-api-key` and `printf "$GOOGLE_API_KEY" \| gcloud secrets versions add --data-file=-` | Creates the secret, then adds the key as version 1 via stdin (not argv, so it doesn't show in `ps` or shell history). |
| 6 | `gcloud secrets add-iam-policy-binding … --role=roles/secretmanager.secretAccessor` | Grants *only* this service account read access to *only* this secret. |
| 7 | `gcloud builds submit --tag $IMAGE .` | Uploads the build context (filtered by `.gcloudignore`), builds the Dockerfile on Cloud Build, and pushes the image. The tag is the git SHA, so every image is traceable to a commit. |
| 8 | `gcloud run deploy …` | Creates a new revision (flags below). |

`gcloud run deploy` flags:

| Flag | Meaning |
|---|---|
| `--service-account` | Run as the least-privilege SA from step 4. |
| `--set-secrets GOOGLE_API_KEY=gemini-api-key:latest` | Mount the secret as an env var. The app sees a key, so `LLM_MODE=auto` picks Gemini. |
| `--min-instances 0 --max-instances 1` | Scale to zero; never more than one instance (see trade-off above). |
| `--concurrency 20` | Up to 20 in-flight requests per instance. Most of the time goes to waiting on Gemini, so this is plenty. |
| `--cpu 1 --memory 1Gi` | FAISS index + catalog take ~100 MB; 1 GiB leaves headroom. |
| `--cpu-boost` | Extra CPU during start-up, which shortens cold starts. |
| `--timeout 60` | Kill requests stuck longer than 60 s (e.g. a hung LLM call). |
| `--allow-unauthenticated` | Public URL for the demo (`PUBLIC=0` requires IAM auth instead). |

> **Public endpoint ⇒ public Gemini spend.** `max-instances=1` caps compute cost, but anyone
> with the URL can still spend your API quota. Set a quota / budget alert on the key in
> Google AI Studio, or deploy with `PUBLIC=0`.

## Check it

```bash
URL=$(gcloud run services describe shopping-assistant --region us-central1 --format='value(status.url)')
curl $URL/health                        # {"status":"ok","llm":"gemini:gemini-3.8-flash",...}
open $URL                               # chat demo page
gcloud run services logs read shopping-assistant --region us-central1 --limit 50
```

## Rollback

```bash
gcloud run revisions list --service shopping-assistant --region us-central1
gcloud run services update-traffic shopping-assistant --region us-central1 --to-revisions REVISION=100
```

## Deploying from GitHub Actions (optional): Workload Identity Federation

**The concept:** instead of storing a long-lived service-account JSON key in GitHub (which is
easy to leak and never expires), GitHub mints a short-lived OIDC token per workflow run. GCP
trusts tokens from *your repo only*, and exchanges them for ~1 hour of credentials on a deploy
service account. No secrets are stored in GitHub at all.

One-time setup (replace `OWNER/REPO`):

```bash
PROJECT_ID=my-recsys-demo
PROJECT_NUMBER=$(gcloud projects describe $PROJECT_ID --format='value(projectNumber)')
DEPLOY_SA=github-deployer@$PROJECT_ID.iam.gserviceaccount.com

# 1) An identity pool + a GitHub OIDC provider that only accepts tokens from your repo
gcloud iam workload-identity-pools create github --location=global
gcloud iam workload-identity-pools providers create-oidc github-oidc \
  --location=global --workload-identity-pool=github \
  --issuer-uri=https://token.actions.githubusercontent.com \
  --attribute-mapping=google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref \
  --attribute-condition="assertion.repository=='OWNER/REPO' && assertion.ref=='refs/heads/main'"

# 2) A deploy service account with ONLY what "build + deploy" needs (CI runs deploy.sh with
#    SETUP=0, so it never enables APIs, creates accounts, or touches secrets)
gcloud iam service-accounts create github-deployer
for role in roles/run.developer roles/cloudbuild.builds.editor roles/storage.admin \
            roles/serviceusage.serviceUsageConsumer roles/logging.viewer; do
  gcloud projects add-iam-policy-binding $PROJECT_ID --member=serviceAccount:$DEPLOY_SA --role=$role --condition=None
done
# read (not write) images, on the one registry only: Cloud Run checks the deployer can read the image
gcloud artifacts repositories add-iam-policy-binding recsys --location=us-central1 \
  --member=serviceAccount:$DEPLOY_SA --role=roles/artifactregistry.reader
# "act as" only two specific accounts: the app's runtime account and the Cloud Build account
gcloud iam service-accounts add-iam-policy-binding shopping-assistant-sa@$PROJECT_ID.iam.gserviceaccount.com \
  --member=serviceAccount:$DEPLOY_SA --role=roles/iam.serviceAccountUser
gcloud iam service-accounts add-iam-policy-binding $PROJECT_NUMBER-compute@developer.gserviceaccount.com \
  --member=serviceAccount:$DEPLOY_SA --role=roles/iam.serviceAccountUser

# 3) Allow workflows from that repo to impersonate the deploy SA
gcloud iam service-accounts add-iam-policy-binding $DEPLOY_SA \
  --role=roles/iam.workloadIdentityUser \
  --member="principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/attribute.repository/OWNER/REPO"
```

Then in GitHub → Settings → Secrets and variables → Actions → **Variables** (not secrets;
none of these are sensitive):

| Variable | Value |
|---|---|
| `DEPLOY_ENABLED` | `true` |
| `GCP_PROJECT_ID` | `my-recsys-demo` |
| `GCP_WIF_PROVIDER` | `projects/PROJECT_NUMBER/locations/global/workloadIdentityPools/github/providers/github-oidc` |
| `GCP_DEPLOY_SA` | `github-deployer@my-recsys-demo.iam.gserviceaccount.com` |

The secret (Gemini key) must already exist in Secret Manager (run `deploy.sh` once locally
with `SET_SECRET=1`). CI never sees the key.

**Why these roles:** `run.developer` can release revisions but can't change who may call the
service (that needs `run.admin`, so CI keeps the current private/public setting).
`cloudbuild.builds.editor` + `storage.admin` let it start builds and upload the source bundle.
`storage.admin` is still broad: it covers every bucket in the project, which is acceptable here
because the project holds no other data. There's no Secret Manager role and only *read* access to the one image registry: Cloud Build
pushes the image itself, and the runtime account reads the secret. If a deploy
fails with `PERMISSION_DENIED`, add exactly the role it names, nothing broader.

**Approval gate:** the deploy job uses the GitHub environment `production`, configured with a
required reviewer and a `main`-only branch policy, so every release waits for a click on
"Review deployments" in the Actions run.

## Observability

- **Logs:** every turn writes one JSON line to stdout (`src/api/main.py: log_turn`). Cloud
  Logging parses it into fields, so you can filter, for example
  `jsonPayload.event="chat" AND jsonPayload.latency_ms>8000`. No user text is logged.
- **Traces (LangSmith):** with `TRACING=1` (the default), the service gets `LANGSMITH_TRACING=true`
  and the `langsmith-api-key` secret, and LangGraph uploads every run's steps with timings,
  prompts and token counts to the LangSmith project `shopping-assistant`. Use a write-only
  "Tracing Only" key. Note that prompts and user messages are sent to LangSmith.
  Run with `TRACING=0` to deploy without it.
- **Alerts:** `alert-error-rate.json` (5xx share > 5% for 5 min, PromQL on Cloud Run's built-in
  `request_count` metric) is sent to an email notification channel. Create it with
  `gcloud monitoring policies create --policy-from-file=...` after adding your channel id under
  `notificationChannels`. There's also a $10/month billing budget with emails at 50% and 100%. A budget
  only alerts and never stops spending; the hard caps are `max-instances=1` and API quotas.
- **Key rotation:** the LangSmith key expires (90 days). Create a new key, then
  `printf '%s' "$NEW_KEY" | gcloud secrets versions add langsmith-api-key --data-file=-` and
  redeploy. `:latest` picks up the new version.

## Troubleshooting

- **`PERMISSION_DENIED` during `gcloud builds submit` in a new project:** newer projects run
  builds as the Compute Engine default service account, which may lack permissions. Grant it
  `roles/artifactregistry.writer`, `roles/logging.logWriter` and `roles/storage.objectViewer`.
- **Container failed to start / port errors:** check `gcloud run services logs read`. The app
  must listen on `$PORT`, which the Dockerfile's `CMD` does.
- **`/confirm` returns 409 after a while:** the instance scaled to zero and in-memory state was
  lost (expected; see trade-off above).

## Tear down

```bash
gcloud run services delete shopping-assistant --region us-central1
gcloud artifacts repositories delete recsys --location us-central1
gcloud secrets delete gemini-api-key
gcloud iam service-accounts delete shopping-assistant-sa@$PROJECT_ID.iam.gserviceaccount.com
```
