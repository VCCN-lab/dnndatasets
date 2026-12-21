"""Tests that pin the command-line surface of ``create_parser``.

The six subcommands, their flags, the default of each flag and its
argparse behaviour are recorded here, so a flag that goes missing or a
default that moves fails a test.
"""


def _surface():
    """The flags and defaults the parser offers, per subcommand."""
    from dnndatasets.cli.main import create_parser

    parser = create_parser()
    subparsers = next(
        action
        for action in parser._actions
        if action.__class__.__name__ == "_SubParsersAction"
    )
    surface = {}
    for name, command in subparsers.choices.items():
        surface[name] = {
            (
                tuple(action.option_strings)
                if action.option_strings
                else action.dest
            ): action.default
            for action in command._actions
            if action.dest != "help"
        }
    return surface


# The flags and defaults each subcommand offers.
_EXPECTED = {
    "list": {
        ("--verbose", "-v"): False,
        ("--format",): "simple",
    },
    "info": {
        "dataset_name": None,
    },
    "download": {
        "dataset_name": None,
        ("-o", "--output-dir"): "./dnndatasets",
        ("--n-ids",): None,
        ("-c", "--categories"): None,
        ("-s", "--splits"): None,
        ("--n-per-category",): None,
        ("--random-seed",): None,
        ("--force",): False,
        ("--no-progress",): False,
        ("--cache-dir",): None,
        ("--subsets",): None,
        ("--files-per-identity",): None,
        ("--folds",): None,
        ("--supercategories",): None,
        ("--files-per-supercategory",): None,
        ("--n-categories",): None,
        ("--include-features",): False,
        ("--auth-token",): None,
        ("--password-file",): None,
    },
    "boilerplate": {
        "dataset_dir": None,
        ("-f", "--format"): "text",
        ("-o", "--output"): None,
    },
    "inspect": {
        "dataset_dir": None,
        ("-s", "--split"): "train",
    },
    "ls": {
        "base_dir": "./dnndatasets",
    },
}


# The argparse behaviour of each flag: action class, type, choices,
# nargs and required. A flag can keep its name and default and still
# change what the command accepts, for example by losing `type=int` on
# --n-per-category or the `choices` on --format.
_BEHAVIOUR = {
    "list": {
        ("--verbose", "-v"): ("_StoreTrueAction", None, None, 0, False),
        ("--format",): (
            "_StoreAction",
            None,
            ("json", "simple", "table"),
            None,
            False,
        ),
    },
    "info": {
        "dataset_name": ("_StoreAction", None, None, None, True),
    },
    "download": {
        "dataset_name": ("_StoreAction", None, None, None, True),
        ("-o", "--output-dir"): ("_StoreAction", None, None, None, False),
        ("--n-ids",): ("_StoreAction", "int", None, None, False),
        ("-c", "--categories"): ("_StoreAction", None, None, None, False),
        ("-s", "--splits"): ("_StoreAction", None, None, None, False),
        ("--n-per-category",): ("_StoreAction", "int", None, None, False),
        ("--random-seed",): ("_StoreAction", "int", None, None, False),
        ("--force",): ("_StoreTrueAction", None, None, 0, False),
        ("--no-progress",): ("_StoreTrueAction", None, None, 0, False),
        ("--cache-dir",): ("_StoreAction", None, None, None, False),
        ("--subsets",): ("_StoreAction", None, None, None, False),
        ("--files-per-identity",): (
            "_StoreAction",
            "int",
            None,
            None,
            False,
        ),
        ("--folds",): ("_StoreAction", None, None, None, False),
        ("--supercategories",): ("_StoreAction", None, None, None, False),
        ("--files-per-supercategory",): (
            "_StoreAction",
            "int",
            None,
            None,
            False,
        ),
        ("--n-categories",): ("_StoreAction", "int", None, None, False),
        ("--include-features",): ("_StoreTrueAction", None, None, 0, False),
        ("--auth-token",): ("_StoreAction", None, None, None, False),
        ("--password-file",): ("_StoreAction", None, None, None, False),
    },
    "boilerplate": {
        "dataset_dir": ("_StoreAction", None, None, None, True),
        ("-f", "--format"): (
            "_StoreAction",
            None,
            ("both", "json", "latex", "text"),
            None,
            False,
        ),
        ("-o", "--output"): ("_StoreAction", None, None, None, False),
    },
    "inspect": {
        "dataset_dir": ("_StoreAction", None, None, None, True),
        ("-s", "--split"): ("_StoreAction", None, None, None, False),
    },
    "ls": {
        "base_dir": ("_StoreAction", None, None, "?", False),
    },
}


def _behaviour():
    """The argparse behaviour of every flag, per subcommand."""
    from dnndatasets.cli.main import create_parser

    parser = create_parser()
    subparsers = next(
        action
        for action in parser._actions
        if action.__class__.__name__ == "_SubParsersAction"
    )
    recorded = {}
    for name, command in subparsers.choices.items():
        recorded[name] = {
            (
                tuple(action.option_strings)
                if action.option_strings
                else action.dest
            ): (
                action.__class__.__name__,
                getattr(action.type, "__name__", action.type),
                tuple(sorted(action.choices)) if action.choices else None,
                action.nargs,
                action.required,
            )
            for action in command._actions
            if action.dest != "help"
        }
    return recorded


def test_every_flag_keeps_its_argparse_behaviour():
    """The parser offers exactly the recorded subcommands, each exactly
    the recorded flags, and each flag has its recorded default and its
    recorded action, type, choices, nargs and required."""
    surface = _surface()
    recorded = _behaviour()

    assert sorted(surface) == sorted(_EXPECTED)
    for name, expected in _EXPECTED.items():
        assert sorted(map(str, surface[name])) == sorted(
            map(str, expected)
        ), name
        for flag, default in expected.items():
            assert surface[name][flag] == default, f"{name} {flag}"
    for name, expected in _BEHAVIOUR.items():
        for flag, signature in expected.items():
            assert recorded[name][flag] == signature, f"{name} {flag}"
