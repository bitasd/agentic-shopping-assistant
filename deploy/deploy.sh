#!/usr/bin/env bash
# Build with Cloud Build -> push to Artifact Registry -> deploy to Cloud Run.
#
#   PROJECT_ID=my-proj ./deploy/deploy.sh               # run everything
#   PROJECT_ID=my-proj STEP=1 ./deploy/deploy.sh        # pause before every gcloud command
#   PROJECT_ID=my-proj PUBLIC=0 ./deploy/deploy.sh      # require IAM auth to call the service
#   PROJECT_ID=my-proj SETUP=0 ./deploy/deploy.sh       # build + deploy only (what CI runs)
#
# First run only: put the Gemini key in Secret Manager (read from env, never echoed):
#   GOOGLE_API_KEY=... PROJECT_ID=my-proj SET_SECRET=1 ./deploy/deploy.sh
#
# Idempotent: safe to re-run; existing resources are reused. See deploy/README.md.
set -euo pipefail  # exit on error, on unset variables, and on failures inside pipes

: "${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-shopping-assistant}"
REPO="${REPO:-recsys}"                         # Artifact Registry repository name
SECRET="${SECRET:-gemini-api-key}"             # Secret Manager secret holding the API key
RUNTIME_SA="${SERVICE}-sa@${PROJECT_ID}.iam.gserviceaccount.com"
TAG="${TAG:-$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d-%H%M%S)}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO}/${SERVICE}:${TAG}"
PUBLIC="${PUBLIC:-1}"
STEP="${STEP:-0}"
SETUP="${SETUP:-1}"
TRACING="${TRACING:-1}"  # 1 = send LangGraph traces to LangSmith (needs the langsmith-api-key secret)
LS_SECRET="langsmith-api-key"  # 1 = first-time setup + deploy (you, locally); 0 = build + deploy only (CI)

step() {  # step "why" cmd args...   -> explain, optionally pause, run
  local why="$1"; shift
  printf '\n\033[1m==> %s\033[0m\n    $ %s\n' "$why" "$*"
  if [[ "$STEP" == "1" ]]; then read -r -p "    run it? [Y/n] " a; [[ "$a" =~ ^[Nn] ]] && return 0; fi
  "$@"
}

cd "$(dirname "$0")/.."

# 0. Recommender artifacts must exist locally: they're baked into the image.
if [[ ! -f artifacts/faiss.index ]]; then
  step "Build recommender artifacts (embeddings, FAISS index, co-occurrence)" \
    uv run --extra build python -m recsys.build
fi

step "Point gcloud at the project (all later commands use it)" \
  gcloud config set project "$PROJECT_ID"

# 1-6. One-time setup. Skipped in CI (SETUP=0), whose deploy account deliberately has no
#      permission to enable APIs, create accounts, or touch secrets (least privilege).
if [[ "$SETUP" == "1" ]]; then

step "Enable the APIs we use (no-op if already enabled; takes ~1 min the first time)" \
  gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
    artifactregistry.googleapis.com secretmanager.googleapis.com

if ! gcloud artifacts repositories describe "$REPO" --location "$REGION" >/dev/null 2>&1; then
  step "Create a Docker repository in Artifact Registry (where images are stored)" \
    gcloud artifacts repositories create "$REPO" --repository-format=docker \
      --location="$REGION" --description="Shopping assistant images"
fi

if ! gcloud iam service-accounts describe "$RUNTIME_SA" >/dev/null 2>&1; then
  step "Create a dedicated runtime service account (identity the container runs as)" \
    gcloud iam service-accounts create "${SERVICE}-sa" --display-name="${SERVICE} runtime"
fi

if ! gcloud secrets describe "$SECRET" >/dev/null 2>&1; then
  step "Create the secret container in Secret Manager (no value yet)" \
    gcloud secrets create "$SECRET" --replication-policy=automatic
  SET_SECRET="${SET_SECRET:-1}"
fi
if [[ "${SET_SECRET:-0}" == "1" ]]; then
  : "${GOOGLE_API_KEY:?export GOOGLE_API_KEY to store it in Secret Manager}"
  # printf | --data-file=- : the key goes through stdin, never into argv or shell history.
  printf '\n\033[1m==> Store GOOGLE_API_KEY as a new secret version (value read from stdin)\033[0m\n'
  printf '%s' "$GOOGLE_API_KEY" | gcloud secrets versions add "$SECRET" --data-file=-
fi

step "Let ONLY the runtime service account read ONLY this secret (least privilege)" \
  gcloud secrets add-iam-policy-binding "$SECRET" \
    --member="serviceAccount:${RUNTIME_SA}" --role=roles/secretmanager.secretAccessor \
    --condition=None --quiet

if [[ "$TRACING" == "1" ]]; then
  if ! gcloud secrets describe "$LS_SECRET" >/dev/null 2>&1; then
    : "${LANGSMITH_API_KEY:?export LANGSMITH_API_KEY (or run with TRACING=0)}"
    step "Create the LangSmith key secret" \
      gcloud secrets create "$LS_SECRET" --replication-policy=automatic
    printf '\n\033[1m==> Store LANGSMITH_API_KEY as a secret version (value read from stdin)\033[0m\n'
    printf '%s' "$LANGSMITH_API_KEY" | gcloud secrets versions add "$LS_SECRET" --data-file=-
  fi
  step "Let ONLY the runtime service account read the LangSmith key" \
    gcloud secrets add-iam-policy-binding "$LS_SECRET" \
      --member="serviceAccount:${RUNTIME_SA}" --role=roles/secretmanager.secretAccessor \
      --condition=None --quiet
fi

fi  # end of one-time setup

step "Build the image remotely with Cloud Build (linux/amd64) and push it to Artifact Registry" \
  gcloud builds submit --tag "$IMAGE" --region "$REGION" .

# Who may call the service is only set during setup: changing it needs run.admin, which the CI
# account doesn't have. With SETUP=0 the service keeps its current private/public setting.
# LangSmith tracing: LangGraph reads these env vars and uploads each run's steps (spans).
SECRETS="GOOGLE_API_KEY=${SECRET}:latest"
ENV_VARS="LLM_MODE=auto"
if [[ "$TRACING" == "1" ]]; then
  SECRETS+=",LANGSMITH_API_KEY=${LS_SECRET}:latest"
  ENV_VARS+=",LANGSMITH_TRACING=true,LANGSMITH_PROJECT=${SERVICE}"
fi

AUTH_FLAG=()
if [[ "$SETUP" == "1" ]]; then
  AUTH_FLAG=($([[ "$PUBLIC" == "1" ]] && echo --allow-unauthenticated || echo --no-allow-unauthenticated))
fi
step "Deploy a new Cloud Run revision from that image" \
  gcloud run deploy "$SERVICE" \
    --image "$IMAGE" \
    --region "$REGION" \
    --service-account "$RUNTIME_SA" \
    --set-secrets "$SECRETS" \
    --set-env-vars "$ENV_VARS" \
    --min-instances 0 \
    --max-instances 1 \
    --concurrency 20 \
    --cpu 1 --memory 1Gi \
    --cpu-boost \
    --timeout 60 \
    ${AUTH_FLAG[@]+"${AUTH_FLAG[@]}"}

URL=$(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')
echo
echo "Deployed: $URL"
if [[ "$SETUP" == "0" ]]; then
  :  # CI: access setting unknown here; the smoke test lives in the CI docker job
elif [[ "$PUBLIC" == "1" ]]; then
  echo "Health:   $(curl -fsS "$URL/health" || echo 'not reachable yet; retry in a few seconds')"
else
  echo "Health:   curl -H \"Authorization: Bearer \$(gcloud auth print-identity-token)\" $URL/health"
fi
