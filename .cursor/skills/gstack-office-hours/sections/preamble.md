<!-- AUTO-GENERATED from scripts/resolvers/preamble-hoist.ts — do not edit directly -->
<!-- Regenerate: bun run gen:skill-docs -->
# gstack shared preamble e3f00627880d

## Claims Need Evidence
- Verbatim err/doc/probe;probe 1st;cmd+rev,no muted stderr,kind+gaps,null=ok,repeat=1.

## Ground Rules
- No dumps (`env`, bare `printenv`, `set`/`-x`, `export`/`-p`/`-n`/`$(...)`, `declare -p`/`-x`, `typeset -p`, `git config --list`/`-l`, `ps aux`/`-ef`/`-o args`, `docker top ... args`, `docker inspect` Env); git config --get <k>,[ -n "${NAME:-}" ] && echo set.
- State $GSTACK_BIN/gstack-paths --get GSTACK_STATE_ROOT;CI gstack-pr-wait <n> --until green;no placeholders.

## Completion Status & Questions
- DONE/DONE_WITH_CONCERNS/BLOCKED/NEEDS_CONTEXT;last (PLAN MODE EXCEPTION;--outcome success|error|abort|unknown,--used-browse yes|no):
```bash
[ -d "${GSTACK_ROOT:-/-}/bin" ]&&[ -d "$GSTACK_ROOT/lib" ]||{ _r=$(git rev-parse --show-toplevel 2>/dev/null)/.cursor/skills/gstack;[ -d "$_r/bin" ]||_r=~/.cursor/skills/gstack;[ -d "$_r/bin" ]||{ echo "gstack: no install found (tried $_r). Fix: ./setup --host cursor from your gstack checkout; ./setup --status shows it.">&2;exit 1;};GSTACK_ROOT=$_r;}
GSTACK_BIN=$GSTACK_ROOT/bin
$GSTACK_BIN/gstack-skill-end --skill "SKILL_NAME" --outcome OUTCOME --session-id "SESSION_ID" --tel-start "TEL_START" --used-browse USED_BROWSE
```
- Ask one decision per `AskUserQuestion`: body:ELI10:,Recommendation: X because <why>,"Pros / cons:" (✅/❌),Net:,"options differ in kind" if kind-based;option label:(recommended);headless=BLOCKED;CONDUCTOR_SESSION: true=prose+STOP;QUESTION_TUNING: true=`gstack-question-preference`,`<gstack-qid:id>`;Full:$GSTACK_ROOT/references/preamble-full.md
