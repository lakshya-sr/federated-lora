"""Describe the bundled Linux ARM64 interpreter for PEX wheel resolution."""

import json

from pex.third_party.packaging.tags import compatible_tags, cpython_tags


if __name__ == "__main__":
    platforms = [f"manylinux_2_{minor}_aarch64" for minor in range(28, 16, -1)]
    platforms += ["manylinux2014_aarch64", "linux_aarch64"]
    tags = [
        *cpython_tags(python_version=(3, 13), abis=["cp313"], platforms=platforms),
        *compatible_tags(python_version=(3, 13), interpreter="cp313", platforms=platforms),
    ]
    print(json.dumps({
        "marker_environment": {
            "implementation_name": "cpython",
            "implementation_version": "3.13.18",
            "os_name": "posix",
            "platform_machine": "aarch64",
            "platform_python_implementation": "CPython",
            "platform_system": "Linux",
            "python_full_version": "3.13.18",
            "python_version": "3.13",
            "sys_platform": "linux",
        },
        "compatible_tags": [str(tag) for tag in tags],
    }, indent=2))
