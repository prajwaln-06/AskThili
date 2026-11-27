"""Command-line entry point: `python -m app.cli --help`."""
import argparse
import random
from pathlib import Path

from app import core


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return number


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="educational-content-expander", description="Expand short phrases or bullet points into sentences for lesson plans.")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("hello", help="check that everything is wired up")
    ex = sub.add_parser("expand", help="expand a short phrase")
    ex.add_argument("text", help='the phrase, in quotes, for example "plants need"')
    ex.add_argument("--words", type=positive_int, default=20, help="most words to add (default: 20)")
    ex.add_argument("--count", type=positive_int, default=1, help="number of suggestions (default: 1)")
    ex.add_argument("--seed", type=int, help="use a number to get repeatable results")
    ex.add_argument("--corpus", default=core.DEFAULT_CORPUS, help="your own .txt training file")
    ex.add_argument("--save", help="also save the suggestions to this file")
    args = parser.parse_args(argv)

    if args.command == "hello":
        print("Educational Content Expander is ready. Open README.md for your milestones.")
        return

    try:
        model = core.NGramModel().train(core.load_corpus(args.corpus))
        rng = random.Random(args.seed)
        results: list[str] = []
        # Different tries can give the same sentence, so try a few extra times.
        for _ in range(args.count * 10):
            sentence = core.expand(model, args.text, max_words=args.words, rng=rng)
            if sentence not in results:
                results.append(sentence)
            if len(results) == args.count:
                break
        output = "\n".join(f"{i}. {s}" for i, s in enumerate(results, 1))
        print(output)
        if len(results) < args.count:
            print(f"(Only {len(results)} different suggestion(s) found.)")
        if args.save:
            Path(args.save).write_text(output + "\n", encoding="utf-8")
            print(f"Saved to {args.save}")
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
