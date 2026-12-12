#!/usr/bin/env bash
# One-time deploy of the private session-log endpoint. Run in your own shell
# after `gcloud auth login`. Prints the function URL and the key once.
set -euo pipefail

PROJECT="${PROJECT:-$(gcloud config get-value project)}"
REGION="${REGION:-us-east4}"
BUCKET="${BUCKET:-${PROJECT}-agent-session-logs}"
SA="session-log-writer"
SA_EMAIL="${SA}@${PROJECT}.iam.gserviceaccount.com"
cd "$(dirname "$0")"

gcloud services enable cloudfunctions.googleapis.com run.googleapis.com \
  cloudbuild.googleapis.com secretmanager.googleapis.com artifactregistry.googleapis.com \
  --project "$PROJECT"

gcloud storage buckets describe "gs://$BUCKET" --project "$PROJECT" >/dev/null 2>&1 ||
  gcloud storage buckets create "gs://$BUCKET" --project "$PROJECT" --location "$REGION" \
    --uniform-bucket-level-access --public-access-prevention
echo '{"rule":[{"action":{"type":"Delete"},"condition":{"age":365}}]}' >/tmp/lifecycle.json
gcloud storage buckets update "gs://$BUCKET" --lifecycle-file=/tmp/lifecycle.json

gcloud iam service-accounts describe "$SA_EMAIL" --project "$PROJECT" >/dev/null 2>&1 ||
  gcloud iam service-accounts create "$SA" --project "$PROJECT"
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" \
  --member "serviceAccount:$SA_EMAIL" --role roles/storage.objectCreator >/dev/null

KEY="$(openssl rand -hex 24)"
if gcloud secrets describe session-log-key --project "$PROJECT" >/dev/null 2>&1; then
  printf %s "$KEY" | gcloud secrets versions add session-log-key --data-file=- --project "$PROJECT"
else
  printf %s "$KEY" | gcloud secrets create session-log-key --data-file=- --project "$PROJECT"
fi
gcloud secrets add-iam-policy-binding session-log-key --project "$PROJECT" \
  --member "serviceAccount:$SA_EMAIL" --role roles/secretmanager.secretAccessor >/dev/null

gcloud functions deploy session-log --gen2 --project "$PROJECT" --region "$REGION" \
  --runtime python312 --source . --entry-point ingest --trigger-http --allow-unauthenticated \
  --service-account "$SA_EMAIL" --set-env-vars "BUCKET=$BUCKET" \
  --set-secrets "LOG_KEY=session-log-key:latest"

URL="$(gcloud functions describe session-log --gen2 --region "$REGION" --project "$PROJECT" --format='value(serviceConfig.uri)')"
echo
echo "AGENT_LOG_URL=$URL"
echo "AGENT_LOG_KEY=$KEY   (shown once; copy it now)"
