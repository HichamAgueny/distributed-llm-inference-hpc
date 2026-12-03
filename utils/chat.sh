#!/usr/bin/env bash
set -uo pipefail

# Configuration (override via environment variables if needed)
BASE_URL="${BASE_URL:-http://127.0.0.1:8000/v1}"
MAX_TOKENS="${MAX_TOKENS:-256}"
TEMPERATURE="${TEMPERATURE:-0.7}"
SYSTEM_PROMPT="${SYSTEM_PROMPT:-You are a helpful AI assistant.}"

for cmd in curl jq; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        printf 'Error: %s is required but not found in PATH.\n' "$cmd" >&2
        exit 1
    fi
done

# Colours for interactive terminals only
if [[ -t 1 && -z ${NO_COLOR:-} ]]; then
    CYAN=$'\033[1;36m'; GREEN=$'\033[1;32m'
    YELLOW=$'\033[1;33m'; RESET=$'\033[0m'
else
    CYAN=''; GREEN=''; YELLOW=''; RESET=''
fi

# Bypass the proxy for this local inference service.
CURL=(curl --noproxy '*' --silent --show-error --connect-timeout 5 --max-time 180)

# Discover the model ID directly from the server.
if ! models=$("${CURL[@]}" --fail "${BASE_URL}/models"); then
    printf 'Cannot reach LLM inference server at %s\n' "$BASE_URL" >&2
    exit 1
fi
if ! MODEL=$(jq -er '.data[0].id | strings | select(length > 0)' <<< "$models"); then
    printf 'No model found in the server response.\n' >&2
    exit 1
fi

initial_messages() {
    jq -cn --arg system "$SYSTEM_PROMPT" '[{role:"system",content:$system}]'
}
messages=$(initial_messages)

printf '\n%s============================================================%s\n' "$CYAN" "$RESET"
printf '%s             LLM inference server | Interactive Chat%s\n' "$CYAN" "$RESET"
printf '%s============================================================%s\n' "$CYAN" "$RESET"
printf 'Model  : %s\nServer : %s\n' "$MODEL" "$BASE_URL"
printf 'Commands: /clear (reset history), /exit (quit)\n'
printf 'Press Ctrl+D to exit.\n'

while true; do
    printf '\n%sYou > %s' "$GREEN" "$RESET"
    if ! IFS= read -r prompt; then
        break
    fi

    case "$prompt" in
        /exit|/quit|exit|quit) break ;;
        /clear)
            messages=$(initial_messages)
            printf '%sConversation cleared.%s\n' "$YELLOW" "$RESET"
            continue ;;
        '') continue ;;
    esac

    # Use jq to escape arbitrary input safely and retain prior turns.
    pending=$(jq -c --arg prompt "$prompt" '. + [{role:"user",content:$prompt}]' <<< "$messages")
    if ! payload=$(jq -cn \
        --arg model "$MODEL" \
        --argjson messages "$pending" \
        --argjson max_tokens "$MAX_TOKENS" \
        --argjson temperature "$TEMPERATURE" \
        '{model:$model,messages:$messages,max_tokens:$max_tokens,temperature:$temperature,stream:false}'); then
        printf 'Invalid generation configuration.\n' >&2
        continue
    fi

    if ! response=$("${CURL[@]}" \
        -H 'Content-Type: application/json' \
        --data-binary @- \
        "${BASE_URL}/chat/completions" <<< "$payload"); then
        printf '\n%sRequest failed; history unchanged.%s\n' "$YELLOW" "$RESET"
        continue
    fi

    if ! answer=$(jq -er '.choices[0].message.content | strings' <<< "$response"); then
        printf '\n%sServer returned an error or unexpected response:%s\n' "$YELLOW" "$RESET"
        jq -r '.error.message // .message // .' <<< "$response" 2>/dev/null || printf '%s\n' "$response"
        printf 'Try /clear if the conversation exceeds the context limit.\n'
        continue
    fi

    printf '\n%sAssistant > %s%s\n' "$CYAN" "$RESET" "$answer"
    messages=$(jq -c --arg answer "$answer" '. + [{role:"assistant",content:$answer}]' <<< "$pending")

    # Report token usage if provided by the server.
    usage=$(jq -r 'if .usage and .usage.total_tokens != null then "[Tokens: prompt \(.usage.prompt_tokens // "?") | generated \(.usage.completion_tokens // "?") | total \(.usage.total_tokens)]" else empty end' <<< "$response")
    if [[ -n "$usage" ]]; then
        printf '%s%s%s\n' "$YELLOW" "$usage" "$RESET"
    fi
done

printf '\n%sChat session ended.%s\n' "$CYAN" "$RESET"
