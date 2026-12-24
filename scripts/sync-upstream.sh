#!/usr/bin/env bash
set -euo pipefail

BRANCH="unithos-pms"
UPSTREAM_REF="upstream/develop"
DRY_RUN=0
CONTINUE=0
DO_PUSH=0

usage() {
	cat <<'EOF'
Usage: ./scripts/sync-upstream.sh [OPTIONS]

Safely merges upstream Kamra PMS changes into the UnitHOS branch, auto-clears
conflicts in the prebuilt SPA bundle (kamra/public/frontend/), validates Python
and frontend checks, rebuilds the SPA, and commits the merge.

Options:
  --branch <name>         Target branch to sync (default: unithos-pms)
  --upstream-ref <ref>    Upstream ref to merge (default: upstream/develop)
  --dry-run               Fetch upstream and show incoming commits + overlap only
  --continue              Resume verification, build, commit (and optional push)
                          after resolving source conflicts
  --push                  Push origin <branch> after the merge commit succeeds
  -h, --help              Show this help message
EOF
}

while [ $# -gt 0 ]; do
	case "$1" in
		--branch)
			if [ $# -lt 2 ]; then
				echo "Error: --branch requires a value." >&2
				exit 1
			fi
			BRANCH="$2"
			shift 2
			;;
		--upstream-ref)
			if [ $# -lt 2 ]; then
				echo "Error: --upstream-ref requires a value." >&2
				exit 1
			fi
			UPSTREAM_REF="$2"
			shift 2
			;;
		--dry-run)
			DRY_RUN=1
			shift
			;;
		--continue)
			CONTINUE=1
			shift
			;;
		--push)
			DO_PUSH=1
			shift
			;;
		-h|--help)
			usage
			exit 0
			;;
		*)
			echo "Error: Unknown option: $1" >&2
			usage >&2
			exit 1
			;;
	esac
done

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"
GIT_DIR="$(git rev-parse --git-dir)"

if [ "$CONTINUE" -eq 0 ]; then
	if [ -n "$(git status --porcelain)" ]; then
		echo "Error: Working tree is not clean. Commit or stash your changes first." >&2
		git status --short >&2
		exit 1
	fi

	CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
	if [ "$CURRENT_BRANCH" != "$BRANCH" ]; then
		echo "Switching branch: $CURRENT_BRANCH -> $BRANCH"
		git checkout "$BRANCH"
	fi

	UPSTREAM_REMOTE="${UPSTREAM_REF%%/*}"
	if ! git remote get-url "$UPSTREAM_REMOTE" >/dev/null 2>&1; then
		echo "Error: Remote '$UPSTREAM_REMOTE' does not exist." >&2
		exit 1
	fi

	echo "Fetching $UPSTREAM_REMOTE..."
	git fetch "$UPSTREAM_REMOTE"

	INCOMING_COUNT="$(git rev-list --count "HEAD..$UPSTREAM_REF")"
	if [ "$INCOMING_COUNT" -eq 0 ]; then
		echo "Already up to date with $UPSTREAM_REF."
		exit 0
	fi

	echo "Incoming commits from $UPSTREAM_REF: $INCOMING_COUNT"
	git log --oneline -n 30 "HEAD..$UPSTREAM_REF"

	if [ "$DRY_RUN" -eq 1 ]; then
		BASE="$(git merge-base HEAD "$UPSTREAM_REF")"
		echo ""
		echo "Files modified on both sides since $BASE (excluding kamra/public/frontend/):"
		OVERLAP="$(comm -12 \
			<(git diff --name-only "$BASE..HEAD" | grep -v '^kamra/public/frontend/' | sort -u) \
			<(git diff --name-only "$BASE..$UPSTREAM_REF" | grep -v '^kamra/public/frontend/' | sort -u) || true)"
		if [ -n "$OVERLAP" ]; then
			echo "$OVERLAP"
		else
			echo "(none)"
		fi
		echo ""
		echo "Dry run complete. Working tree untouched."
		exit 0
	fi

	echo ""
	echo "Merging $UPSTREAM_REF into $BRANCH (no-commit)..."
	git merge --no-commit --no-ff "$UPSTREAM_REF" || true

	# Auto-resolve prebuilt SPA bundle conflicts; npm run build regenerates them cleanly.
	while IFS= read -r f; do
		[ -z "$f" ] && continue
		if git cat-file -e "HEAD:$f" 2>/dev/null; then
			git checkout --ours -- "$f"
			git add -- "$f"
		else
			git rm -f -- "$f"
		fi
	done < <(git diff --name-only --diff-filter=U -- kamra/public/frontend/)

	REMAINING_CONFLICTS="$(git diff --name-only --diff-filter=U || true)"
	if [ -n "$REMAINING_CONFLICTS" ]; then
		echo ""
		echo "Source conflicts require manual resolution before continuing:"
		echo "$REMAINING_CONFLICTS"
		echo ""
		echo "Resolve each file, stage with 'git add <file>', then run:"
		if [ "$DO_PUSH" -eq 1 ]; then
			echo "  ./scripts/sync-upstream.sh --branch $BRANCH --upstream-ref $UPSTREAM_REF --continue --push"
		else
			echo "  ./scripts/sync-upstream.sh --branch $BRANCH --upstream-ref $UPSTREAM_REF --continue"
		fi
		exit 2
	fi
fi

# Verification & build phase
if [ ! -f "$GIT_DIR/MERGE_HEAD" ]; then
	echo "Error: No merge in progress (MERGE_HEAD not found)." >&2
	exit 1
fi

REMAINING_CONFLICTS="$(git diff --name-only --diff-filter=U || true)"
if [ -n "$REMAINING_CONFLICTS" ]; then
	echo "Error: Unresolved merge conflicts remain:" >&2
	echo "$REMAINING_CONFLICTS" >&2
	exit 2
fi

echo ""
echo "Running Python AST check..."
python3 -c "import ast, glob; [ast.parse(open(f, encoding='utf-8').read()) for f in glob.glob('kamra/**/*.py', recursive=True)]; print('PYTHON AST OK')"

echo ""
echo "Running standalone Python unit tests..."
UNIT_TESTS=()
for candidate in \
	kamra/tests/test_update_guest_name.py \
	kamra/tests/test_package_override.py \
	kamra/tests/test_employee_booking_rules.py \
	kamra/tests/test_pricing_weekdays.py \
	scripts/test_contract_check.py; do
	if [ -f "$candidate" ]; then
		UNIT_TESTS+=("$candidate")
	fi
done
if [ -f "kamra/tests/test_ui_language_logic.py" ]; then
	UNIT_TESTS+=("kamra.tests.test_ui_language_logic")
fi
python3 -m unittest "${UNIT_TESTS[@]}"

echo ""
echo "Validating and building frontend..."
LOCK_CHANGED=0
if git diff --name-only HEAD MERGE_HEAD -- frontend/package-lock.json | grep -q .; then
	LOCK_CHANGED=1
fi
(
	cd frontend
	if [ "$LOCK_CHANGED" -eq 1 ] || [ ! -d node_modules ]; then
		echo "Installing frontend dependencies (npm ci)..."
		npm ci
	fi
	npm run i18n:check
	npm run languages:check
	npm run guest-count:check
	npm run weekdays:check
	npm run branding:check
	npm run build
)

echo ""
echo "Checking production asset references in index.html..."
grep -q "/assets/kamra/frontend/assets/" kamra/public/frontend/index.html
echo "INDEX ASSETS OK"

echo ""
echo "Running marketplace install checks..."
python3 kamra/scripts/marketplace_install_check.py

UPSTREAM_SHA="$(git rev-parse --short MERGE_HEAD)"
echo ""
echo "Committing merge with $UPSTREAM_REF ($UPSTREAM_SHA)..."
git add -A
git commit -m "chore(merge): sync ${BRANCH} with ${UPSTREAM_REF} (${UPSTREAM_SHA})"

if [ "$DO_PUSH" -eq 1 ]; then
	echo "Pushing origin $BRANCH..."
	git push origin "$BRANCH"
else
	echo ""
	echo "Merge committed locally. To push, run:"
	echo "  git push origin $BRANCH"
fi
