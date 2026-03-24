"""
Inference entry point for sentiment classifier.
"""

import argparse
from src.inference import SentimentPredictor


def main():
    parser = argparse.ArgumentParser(description="Sentiment Inference")
    parser.add_argument(
        "--model_path",
        type=str,
        default="outputs/best_model",
        help="Path to saved model directory",
    )
    parser.add_argument(
        "--model_name",
        type=str,
        default="distilbert-base-uncased",
        help="HuggingFace model name",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Single text to classify",
    )

    args = parser.parse_args()

    print("Loading model...")
    predictor = SentimentPredictor(
        model_path=args.model_path,
        model_name=args.model_name,
    )
    print("Model loaded.\n")

    if args.text:
        result = predictor.predict(args.text)
        print(f"Text:       {args.text}")
        print(f"Sentiment:  {result['label']}")
        print(f"Confidence: {result['confidence']}")
        print(f"Probs:      {result['probabilities']}")
    else:
        # Interactive mode
        print("Interactive mode (type 'quit' to exit)")
        print("-" * 40)
        while True:
            text = input("\nEnter text: ")
            if text.lower() in ("quit", "exit", "q"):
                break
            result = predictor.predict(text)
            print(f"  Sentiment:  {result['label']}")
            print(f"  Confidence: {result['confidence']}")
            print(f"  Probs:      {result['probabilities']}")


if __name__ == "__main__":
    main()
