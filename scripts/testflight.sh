#!/bin/zsh
# Archive Watershed and upload it to App Store Connect for TestFlight.
#
# Needs a paid Apple Developer Program team (the free Personal Team can't
# upload) and an app record in App Store Connect with this bundle ID
# (com.mpesce.watershed). Sign in with either:
#   - Xcode → Settings → Accounts, using the paid Apple ID, or
#   - an App Store Connect API key: set ASC_KEY_ID and ASC_ISSUER_ID, with the
#     key at ~/.appstoreconnect/private_keys/AuthKey_<ASC_KEY_ID>.p8 (or ASC_KEY_PATH).
#
# Usage:
#   TEAM_ID=ABCDE12345 scripts/testflight.sh             archive + upload
#   TEAM_ID=ABCDE12345 scripts/testflight.sh --validate  archive + export an .ipa and
#                                                        validate it (API key needed)
# The build number is a UTC timestamp (YYYYMMDD.HHMM) unless BUILD_NUMBER is set;
# App Store Connect needs a higher one for every upload of the same version.
set -euo pipefail
cd "${0:A:h}/.."

: "${TEAM_ID:?set TEAM_ID to your paid team ID (developer.apple.com → Membership)}"
BUILD_NUMBER="${BUILD_NUMBER:-$(date -u +%Y%m%d.%H%M)}"
MODE=upload
[[ "${1:-}" == "--validate" ]] && MODE=export
ARCHIVE=build/Watershed.xcarchive
EXPORT=build/export

auth=(-allowProvisioningUpdates)
if [[ -n "${ASC_KEY_ID:-}" ]]; then
  : "${ASC_ISSUER_ID:?set ASC_ISSUER_ID along with ASC_KEY_ID}"
  KEY="${ASC_KEY_PATH:-$HOME/.appstoreconnect/private_keys/AuthKey_${ASC_KEY_ID}.p8}"
  [[ -f "$KEY" ]] || { echo "API key not found: $KEY"; exit 1; }
  auth+=(-authenticationKeyPath "$KEY" -authenticationKeyID "$ASC_KEY_ID"
         -authenticationKeyIssuerID "$ASC_ISSUER_ID")
elif [[ $MODE == export ]]; then
  echo "--validate needs ASC_KEY_ID / ASC_ISSUER_ID (altool validates with an API key)"; exit 1
fi

[[ -f Model/Bonsai-27B-1bit/model.safetensors ]] || { echo "Model missing: run scripts/fetch_model.sh"; exit 1; }
xcodegen generate --quiet

echo "== Archiving build $BUILD_NUMBER for team $TEAM_ID"
rm -rf "$ARCHIVE" "$EXPORT"
xcodebuild archive -project Watershed.xcodeproj -scheme Watershed -configuration Release \
  -destination 'generic/platform=iOS' -archivePath "$ARCHIVE" \
  -derivedDataPath build/DerivedData-cli -skipPackagePluginValidation -skipMacroValidation \
  DEVELOPMENT_TEAM="$TEAM_ID" CURRENT_PROJECT_VERSION="$BUILD_NUMBER" "${auth[@]}" \
  | grep -E 'error:|warning: .*(sign|provision|entitlement)|ARCHIVE (SUCCEEDED|FAILED)' || true
[[ -d "$ARCHIVE/Products/Applications/Watershed.app" ]] || { echo "archive failed"; exit 1; }

APP="$ARCHIVE/Products/Applications/Watershed.app"
bytes=$(( $(du -sk "$APP" | cut -f1) * 1024 ))
printf 'App size: %.3f GB = %.3f GiB (App Store Connect limit: "4 GB" uncompressed)\n' \
  $(( bytes / 1e9 )) $(( bytes / 1073741824.0 ))

cat > build/ExportOptions.plist <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>method</key><string>app-store-connect</string>
  <key>destination</key><string>$MODE</string>
  <key>teamID</key><string>$TEAM_ID</string>
  <key>signingStyle</key><string>automatic</string>
  <key>uploadSymbols</key><true/>
  <key>manageAppVersionAndBuildNumber</key><false/>
</dict>
</plist>
PLIST

echo "== Exporting ($MODE)"
xcodebuild -exportArchive -archivePath "$ARCHIVE" -exportPath "$EXPORT" \
  -exportOptionsPlist build/ExportOptions.plist "${auth[@]}"

if [[ $MODE == export ]]; then
  echo "== Validating with App Store Connect"
  xcrun altool --validate-app -f "$EXPORT"/*.ipa -t ios --apiKey "$ASC_KEY_ID" --apiIssuer "$ASC_ISSUER_ID"
else
  echo "Uploaded. The build appears in App Store Connect → TestFlight after processing."
fi
