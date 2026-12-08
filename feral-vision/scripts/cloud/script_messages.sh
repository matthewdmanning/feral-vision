# shellcheck shell=bash
# Structured messages for cloud scripts.
#
# Messages go to stderr, one per line:
#   [<tool>] <STATUS> <STEP> <message>
# STATUS is CHECK (step starts), PASS, INFO, RESULT, FAIL, or NEXT (the action
# to take after a FAIL). Results that other tools consume go to stdout only.
#
# Set message_tool before you source this file.

: "${message_tool:?set message_tool before sourcing script_messages.sh}"

report() {
  printf '[%s] %-6s %-18s %s\n' "$message_tool" "$1" "$2" "$3" >&2
}

# fail STEP CAUSE NEXT_ACTION [EXIT_CODE]
fail() {
  report FAIL "$1" "$2"
  report NEXT "$1" "$3"
  exit "${4:-1}"
}

# run_step STEP NEXT_ACTION COMMAND...
# Runs COMMAND and keeps its stdout in step_output. On failure, reports the
# last error line of COMMAND and the next action, then exits with
# failure_exit_code (default 1).
run_step() {
  local step="$1" next="$2"
  shift 2
  local error_file
  error_file="$(mktemp)"
  step_output="$("$@" 2>"$error_file")" && { rm -f "$error_file"; return 0; }
  local status=$?
  local cause
  cause="$(grep -v '^[[:space:]]*$' "$error_file" | tail -n 1)"
  rm -f "$error_file"
  fail "$step" "${cause:-command exited with status $status}" "$next" "${failure_exit_code:-1}"
}

# require_options NAME... : fails with exit 2 when a named variable is empty.
require_options() {
  local name
  for name in "$@"; do
    if [[ -z "${!name}" ]]; then
      fail ARGS "missing --${name//_/-}" "Pass --${name//_/-}. Run with --help for usage." 2
    fi
  done
}
