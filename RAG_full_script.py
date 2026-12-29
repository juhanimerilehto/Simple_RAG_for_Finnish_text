"""Interactive local retrieval, preserving the original folder workflow."""

import argparse
from studio import execute


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="data", help="PDF or folder")
    parser.add_argument(
        "--semantic", action="store_true", help="Use local latent semantic ranking"
    )
    parser.add_argument("--question", help="Ask once and exit")
    args = parser.parse_args()
    while True:
        try:
            question = args.question or input("Kysymys / question (q to quit): ")
        except (KeyboardInterrupt, EOFError):
            return
        if question.strip().lower() == "q":
            return
        if not question.strip():
            continue
        result = execute(
            dict(path=args.path, question=question, semantic=args.semantic)
        )
        for answer in result["answers"]:
            print(answer["file"])
            if answer["abstained"]:
                print("Ei riittävää näyttöä / Insufficient evidence.")
            else:
                print(f"p. {answer['page']} · {answer['section']}\n{answer['quote']}\n")
        if args.question:
            return


if __name__ == "__main__":
    main()
