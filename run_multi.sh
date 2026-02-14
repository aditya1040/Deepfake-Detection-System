#!/bin/bash
# run_multi.sh
# Temporarily disables tensorflow-metal plugin, runs Streamlit MultiModelApp, then restores it.
# Also forces Keras 2 legacy mode for old .h5 model compatibility.

PLUGIN="/opt/homebrew/lib/python3.11/site-packages/tensorflow-plugins/libmetal_plugin.dylib"

export TF_USE_LEGACY_KERAS=1

if [ -f "$PLUGIN" ]; then
  mv "$PLUGIN" "${PLUGIN}.bak"
  echo "🔇 Metal plugin disabled for this session."
fi

cleanup() {
  if [ -f "${PLUGIN}.bak" ]; then
    mv "${PLUGIN}.bak" "$PLUGIN"
    echo "🔊 Metal plugin restored."
  fi
}
trap cleanup EXIT INT TERM

echo "🚀 Starting Multi-Model Streamlit App..."
streamlit run MultiModelApp.py
