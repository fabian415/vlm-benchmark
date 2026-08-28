#!/bin/bash
set -o errexit


if (( $# != 1 )); then
    echo
    echo "USAGE:"
    echo "    $(basename $0) LLM|VLM"
    echo
    echo "EXAMPLE:"
    echo "    1. To benchmark LLM, run: $(basename $0) LLM"
    echo "    2. To benchmark VLM, run: $(basename $0) VLM"
    echo
    exit 1
fi


yaml_config="$(basename "${0%.sh}-${1,,}.yaml")"
if [[ ! -f "${yaml_config}" ]]; then
    echo "Config file not found: ${yaml_config}"
    exit 1
fi

#model="$(yq -r '.backend.model' "${yaml_config}")"

source .venv-benchmark/bin/activate
guidellm run --config "${yaml_config}" "${@:2}"

