#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

: "${B2_S3_BUCKET:?B2_S3_BUCKET is required}"
: "${B2_PUBLIC_BASE_URL:?B2_PUBLIC_BASE_URL is required}"
: "${GITHUB_SHA:?GITHUB_SHA is required}"
: "${RUNNER_TEMP:?RUNNER_TEMP is required}"
: "${PLATFORM_BACKEND:?PLATFORM_BACKEND is required}"
: "${PLATFORM_ARCHITECTURE:?PLATFORM_ARCHITECTURE is required}"
: "${PLATFORM_VERSION_LOCAL:?PLATFORM_VERSION_LOCAL is required}"
: "${PLATFORM_BUILD_SCRIPT:?PLATFORM_BUILD_SCRIPT is required}"

output_dir="${1:?usage: reconcile_platform_wheels.sh OUTPUT_DIR INDEX_DIR}"
index_root="${2:?missing index output directory}"
rclone="${RUNNER_TEMP}/rclone-bin/rclone"
remote_root="b2:${B2_S3_BUCKET}/platform-wheels/nightly/${PLATFORM_BACKEND}/${PLATFORM_ARCHITECTURE}"
public_root="${B2_PUBLIC_BASE_URL%/}/platform-wheels/nightly/${PLATFORM_BACKEND}/${PLATFORM_ARCHITECTURE}"
state_remote="${remote_root}/_ci/last-built-main.txt"
target_commit="${GITHUB_SHA}"

if [[ ! -x "$rclone" ]]; then
  echo "::error::rclone is not installed at ${rclone}"
  exit 1
fi
if [[ ! -x "$PLATFORM_BUILD_SCRIPT" ]]; then
  echo "::error::Platform build script is not executable: ${PLATFORM_BUILD_SCRIPT}"
  exit 1
fi

# Keep publication tools from the triggering revision across historical checkouts.
publication_tools="$(mktemp -d "${RUNNER_TEMP}/sonar-publication.XXXXXX")"
trap 'rm -rf -- "$publication_tools"' EXIT
for script in generate_nightly_index.py verify_wheel_version.py; do
  cp ".github/scripts/${script}" "${publication_tools}/${script}"
done

encode_path() {
  printf '%s' "${1//+/%2B}"
}

build_with_current_rust_helper() (
  set -e
  local version="$2"
  local helper backup_dir
  local -a helpers=(tools/build_rust.py tools/use_existing_torch.py)
  backup_dir="$(mktemp -d)"
  # shellcheck disable=SC2329 # invoked via trap EXIT
  restore_build_helpers() {
    local status=$?
    for helper in "${helpers[@]}"; do
      if [[ -f "${backup_dir}/$(basename "$helper")" ]]; then
        cp -p -- "${backup_dir}/$(basename "$helper")" "$helper"
      else
        rm -f -- "$helper"
      fi
    done
    rm -rf -- "$backup_dir"
    return "$status"
  }
  # The pinned Dockerfile also needs helpers relocated after historical commits.
  # Preserve existing files (including untracked overrides) on success or failure.
  for helper in "${helpers[@]}"; do
    if [[ -f "$helper" ]]; then
      cp -p -- "$helper" "$backup_dir/"
    fi
  done
  trap restore_build_helpers EXIT
  for helper in "${helpers[@]}"; do
    git show "${target_commit}:${helper}" > "$helper"
  done
  SONAR_VERSION_OVERRIDE="$version" "$PLATFORM_BUILD_SCRIPT" "$output_dir"
)

upload_wheel() {
  local wheel="$1"
  local remote="$2"
  local wheel_name
  local -a upload_command
  wheel_name="$(basename "$wheel")"

  for attempt in {1..5}; do
    echo "Uploading ${wheel_name} (attempt ${attempt}/5)"
    upload_command=(
      "$rclone" copyto "$wheel" "$remote"
      --s3-upload-cutoff 16M
      --s3-chunk-size 16M
      --s3-upload-concurrency 8
      --retries 5
      --low-level-retries 10
      --retries-sleep 5s
      --progress
      --stats 30s
      --stats-one-line
    )
    if command -v timeout >/dev/null 2>&1; then
      upload_command=(
        timeout --signal=TERM --kill-after=30s 20m
        "${upload_command[@]}"
      )
    fi
    if "${upload_command[@]}"; then
      return 0
    fi
    echo "Upload attempt ${attempt}/5 failed; retrying in 15 seconds"
    sleep 15
  done

  echo "::error::Wheel upload failed after 5 attempts"
  return 1
}

find_commit_wheel() {
  local commit="$1"
  "$rclone" lsf \
    "${remote_root}/commits/${commit}" \
    --files-only \
    --include 'sonar-*.whl' 2>/dev/null |
    head -n 1 || true
}

restore_tracked_build_changes() {
  if git diff --quiet && git diff --cached --quiet; then
    return
  fi

  echo "Restoring tracked files modified by the previous build:"
  git status --short --untracked-files=no
  git restore --source=HEAD --staged --worktree -- .
}

write_commit_index() {
  local commit="$1"
  local wheel_name="$2"
  local digest="${3:-}"
  local entries
  local output
  local encoded_name
  local install_command

  entries="$(mktemp "${RUNNER_TEMP}/sonar-platform-entries.XXXXXX")"
  output="$(mktemp "${RUNNER_TEMP}/sonar-platform-index.XXXXXX")"
  encoded_name="$(encode_path "$wheel_name")"
  if [[ -n "$digest" ]]; then
    printf '%s\t%s\t%s\n' \
      "$wheel_name" \
      "${public_root}/commits/${commit}/${encoded_name}" \
      "$digest" >"$entries"
  else
    printf '%s\t%s\n' \
      "$wheel_name" \
      "${public_root}/commits/${commit}/${encoded_name}" >"$entries"
  fi

  install_command="uv pip install sonar --extra-index-url ${public_root}/commits/${commit} --index-strategy first-index"
  if [[ "$PLATFORM_BACKEND" == cuda || "$PLATFORM_BACKEND" == cu130 ]]; then
    install_command+=" --torch-backend ${PLATFORM_VERSION_LOCAL}"
  fi
  python3 "${publication_tools}/generate_nightly_index.py" \
    --entry-file "$entries" \
    --commit "$commit" \
    --title "Sonar ${PLATFORM_BACKEND} wheel for ${commit:0:12}" \
    --description "Precompiled ${PLATFORM_BACKEND} wheel for ${PLATFORM_ARCHITECTURE} at commit ${commit}." \
    --install-command "$install_command" \
    --output "$output"
  "$rclone" copyto \
    "$output" \
    "${remote_root}/commits/${commit}/sonar/index.html"
  rm -f "$entries" "$output"
}

last_built=""
if last_built="$("$rclone" cat "$state_remote" 2>/dev/null)"; then
  last_built="${last_built//$'\r'/}"
  last_built="${last_built//$'\n'/}"
fi

base_commit=""
if [[ "$last_built" =~ ^[0-9a-f]{40}$ ]] &&
  git cat-file -e "${last_built}^{commit}" 2>/dev/null; then
  if git merge-base --is-ancestor "$last_built" "$target_commit"; then
    base_commit="$last_built"
  else
    # A force-push can replace already-built commits with equivalent commits
    # that have new IDs. Resume from the histories' common ancestor so every
    # replacement commit receives a wheel.
    base_commit="$(git merge-base "$last_built" "$target_commit" || true)"
  fi
fi

# The first cu130 push can include revisions that predate cu130 support.
# Without a marker, start at the tip using the parent fallback below.
if [[ -z "$base_commit" && "$PLATFORM_BACKEND" != cu130 ]] &&
  [[ "${PUSH_BEFORE:-}" =~ ^[0-9a-f]{40}$ ]] &&
  [[ ! "${PUSH_BEFORE}" =~ ^0+$ ]] &&
  git cat-file -e "${PUSH_BEFORE}^{commit}" 2>/dev/null &&
  git merge-base --is-ancestor "$PUSH_BEFORE" "$target_commit"; then
  base_commit="$PUSH_BEFORE"
fi

if [[ -z "$base_commit" ]] &&
  git rev-parse "${target_commit}^" >/dev/null 2>&1; then
  base_commit="$(git rev-parse "${target_commit}^")"
fi

if [[ -n "$base_commit" ]]; then
  commits=()
  while IFS= read -r commit; do
    commits+=("$commit")
  done < <(git rev-list --first-parent --reverse "${base_commit}..${target_commit}")
else
  commits=("$target_commit")
fi

echo "Target main commit: ${target_commit}"
echo "Platform: ${PLATFORM_BACKEND}/${PLATFORM_ARCHITECTURE}"
echo "Last reconciled commit: ${last_built:-none}"
echo "Commits requiring reconciliation: ${#commits[@]}"

# macOS bash 3.2 treats "${empty[@]}" as unbound under set -u.
for commit in ${commits[@]+"${commits[@]}"}; do
  # Historical commits before the cutover cannot produce the Sonar distribution.
  if ! git show "${commit}:pyproject.toml" | grep -E '^name *= *"sonar"$' >/dev/null; then
    echo "Skipping pre-Sonar commit ${commit}"
    printf '%s\n' "$commit" | "$rclone" rcat "$state_remote"
    continue
  fi
  # The sync revision fails HIP compilation in skinny_gemms.cuh (fixed in #1829).
  if [[ "$PLATFORM_BACKEND" == rocm && "$commit" != "$target_commit" &&
        "$commit" == b81111a1e50f5e93a4cda5eb5626afc6ec4fcdc6 ]]; then
    echo "::warning::Skipping known broken ROCm build for ${commit} (#1829)"
    continue
  fi
  restore_tracked_build_changes
  git checkout --detach "$commit"
  wheel_name="$(find_commit_wheel "$commit")"

  if [[ -n "$wheel_name" ]]; then
    echo "Commit ${commit} already has ${wheel_name}; skipping build"
    write_commit_index "$commit" "$wheel_name"
  else
    tag="$(git describe --tags --abbrev=0 --match 'v[0-9]*')"
    release="${tag#v}"
    IFS=. read -r major minor patch <<<"$release"
    timestamp="$(date -u +%Y%m%d%H%M%S)"
    short_commit="$(git rev-parse --short=9 "$commit")"
    version="${major}.${minor}.$((patch + 1)).dev${timestamp}+${PLATFORM_VERSION_LOCAL}.g${short_commit}"
    echo "Building ${version} from ${commit}"

    # Calling the subshell in an if/|| would disable errexit inside it, too.
    set +e
    build_with_current_rust_helper "$commit" "$version"
    status=$?
    set -e
    if (( status != 0 )); then
      if [[ "$commit" == "$target_commit" ]] || (( status >= 126 )); then
        exit "$status"
      fi
      echo "::warning::Skipping failed historical ${PLATFORM_BACKEND}/${PLATFORM_ARCHITECTURE} build for ${commit} (exit ${status})"
      continue
    fi
    wheel="$(find "$output_dir" -maxdepth 1 -type f -name '*.whl' -print -quit)"
    if [[ -z "$wheel" ]]; then
      echo "::error::The build did not export a wheel for ${commit}"
      exit 1
    fi
    python3 "${publication_tools}/verify_wheel_version.py" "$wheel" "$version"

    wheel_name="$(basename "$wheel")"
    if command -v sha256sum >/dev/null 2>&1; then
      digest="$(sha256sum "$wheel" | cut -d ' ' -f 1)"
    else
      digest="$(shasum -a 256 "$wheel" | cut -d ' ' -f 1)"
    fi
    upload_wheel \
      "$wheel" \
      "${remote_root}/commits/${commit}/${wheel_name}"

    curl --fail --silent --show-error --location \
      --retry 10 \
      --retry-all-errors \
      --retry-delay 3 \
      --range 0-0 \
      --output /dev/null \
      "${public_root}/commits/${commit}/$(encode_path "$wheel_name")"

    write_commit_index "$commit" "$wheel_name" "$digest"
    rm -f "$wheel"
  fi

  printf '%s\n' "$commit" | "$rclone" rcat "$state_remote"
done

restore_tracked_build_changes
git checkout --detach "$target_commit"

entries="${RUNNER_TEMP}/sonar-${PLATFORM_BACKEND}-${PLATFORM_ARCHITECTURE}.tsv"
: >"$entries"
while IFS= read -r stored_path; do
  [[ -n "$stored_path" ]] || continue
  wheel_name="$(basename "$stored_path")"
  printf '%s\t%s\n' \
    "$wheel_name" \
    "${public_root}/$(encode_path "$stored_path")" >>"$entries"
done < <(
  {
    # New platforms have only commits/. rclone returns 3 for a missing directory.
    "$rclone" lsf \
      "${remote_root}/wheels" \
      --files-only \
      --include 'sonar-*.whl' 2>/dev/null |
      sed 's#^#wheels/#' || [[ $? == 3 ]]
    "$rclone" lsf \
      "${remote_root}/commits" \
      --recursive \
      --files-only \
      --include 'sonar-*.whl' 2>/dev/null |
      sed 's#^#commits/#'
  } | sort -r
)

index_dir="${index_root}/whl/nightly/${PLATFORM_BACKEND}/${PLATFORM_ARCHITECTURE}"
package_dir="${index_dir}/simple/sonar"
nightly_dir="${index_root}/nightly/${PLATFORM_BACKEND}/${PLATFORM_ARCHITECTURE}"
mkdir -p "$package_dir" "$nightly_dir"
install_command="uv pip install sonar --extra-index-url https://sonar.dphn.ai/whl/nightly/${PLATFORM_BACKEND}/${PLATFORM_ARCHITECTURE}/simple --index-strategy first-index"
case "$PLATFORM_BACKEND" in
  cuda|cu130) install_command+=" --torch-backend ${PLATFORM_VERSION_LOCAL}" ;;
  cpu) install_command="curl -LsSf https://sonar.dphn.ai/install.sh | sh -s -- --backend cpu --channel nightly" ;;
esac
python3 "${publication_tools}/generate_nightly_index.py" \
  --entry-file "$entries" \
  --commit "$target_commit" \
  --title "Sonar nightly ${PLATFORM_BACKEND} wheels" \
  --description "Precompiled ${PLATFORM_BACKEND} wheels for ${PLATFORM_ARCHITECTURE} from main." \
  --install-command "$install_command" \
  --output "${index_dir}/index.html"
cp "${index_dir}/index.html" "${package_dir}/index.html"
cp "${index_dir}/index.html" "${nightly_dir}/index.html"
"$rclone" copyto "${index_dir}/index.html" "${remote_root}/index.html"

tip_wheel="$(find_commit_wheel "$target_commit")"
if [[ -z "$tip_wheel" ]]; then
  echo "::error::No ${PLATFORM_BACKEND} wheel is available for ${target_commit}"
  exit 1
fi
"$rclone" copyto \
  "${remote_root}/commits/${target_commit}/sonar/index.html" \
  "${remote_root}/sonar/index.html"
