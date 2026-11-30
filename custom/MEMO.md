# Memo

## Setup

```
# Codex CLI with ChatGPT login (used by the codex_* models).
codex login
codex login status

# Backend environment (macOS: drop the Linux-only "+cpu" torch tags).
cd backend
python3.11 -m venv .venv
sed 's/+cpu//' requirements.txt > /tmp/requirements-mac.txt
.venv/bin/pip install -r /tmp/requirements-mac.txt

# Env files: the examples already include the Codex model.
cp example.env .env                      # LLM_MODEL_CONFIG_CODEX_GPT_6_LUNA="gpt-6-luna"
cp ../frontend/example.env ../frontend/.env   # VITE_LLM_MODELS starts with codex_gpt_6_luna

# example.env enables token tracking, which needs a separate tracker DB and
# otherwise fails every file with "Neo4j credentials are not set properly".
sed -i '' 's/^TRACK_USER_USAGE="true"/TRACK_USER_USAGE="false"/' .env
```

## Neo4j

llm-graph-builder stores everything in Neo4j and needs the APOC plugin.

```
docker run -d --name neo4j-lgb -p 7474:7474 -p 7687:7687 -e NEO4J_AUTH=neo4j/testpassword -e NEO4J_PLUGINS='["apoc"]' neo4j:5
```

```
URI: neo4j://localhost:7687
Username: neo4j
Password: testpassword
Database: neo4j
```

Optionally add these to `backend/.env` (`NEO4J_URI`, `NEO4J_USERNAME`,
`NEO4J_PASSWORD`, `NEO4J_DATABASE`) to skip the connect dialog.
Browser UI: http://localhost:7474

Stop / start later:

```
docker stop neo4j-lgb
docker start neo4j-lgb
```

## Execute

Backend (on the host, not Docker, so it can use the Codex login):

```
cd backend
.venv/bin/uvicorn score:app --reload
```

Frontend:

```
cd frontend
yarn
yarn run dev
```

Open http://localhost:5173, connect to Neo4j, upload a document, select
`codex_gpt_6_luna`, and click Generate Graph.

## Test

```
cd backend
.venv/bin/python -m unittest tests.test_codex
```
