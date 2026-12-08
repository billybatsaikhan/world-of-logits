# Runs the Kaggle CLI with the repo secrets. Tries a legacy key (KAGGLE_USERNAME + KAGGLE_KEY)
# first, then the same secret as a new style KAGGLE_API_TOKEN if Kaggle rejects it.
kag() {
  local out rc
  out=$(kaggle "$@" 2>&1); rc=$?
  if [ $rc -eq 0 ] && ! echo "$out" | grep -qiE "401|403|unauthori[sz]ed|could not find kaggle.json"; then
    echo "$out"; return 0
  fi
  out=$(env -u KAGGLE_KEY KAGGLE_API_TOKEN="$KAGGLE_SECRET" kaggle "$@" 2>&1); rc=$?
  echo "$out"; return $rc
}
