import json

from setuptools import find_packages, setup


def run_setup():
    with open("setup.json", "r", encoding="utf-8") as info:
        kwargs = json.load(info)
    setup(
        package_dir={"": "src"},
        packages=find_packages(where="src", include=["uvsib", "uvsib.*"]),
        # Non-Python resources and the helper scripts that are staged into
        # calculations at runtime (they are read as files, not imported).
        package_data={
            "uvsib.codes": [
                "files/*",
                "files/molecular_references/*",
                "files/sqs_parents/*",
            ],
            "uvsib.workchains": ["*.yaml"],
        },
        include_package_data=True,
        **kwargs
    )


if __name__ == "__main__":
    run_setup()
