import sys
from src.digits_classifier_service import DigitsClassifierService


def main():
    service = DigitsClassifierService()

    if len(sys.argv) > 1:
        image_path = sys.argv[1]
        print(f"Training classifier...")
        service.train()

        print(f"\nPredicting digit from image: {image_path}")
        prediction, img_array = service.predict_from_image(image_path)

        print(f"Predicted digit: {prediction}")
        print(f"\nProcessed image array (8x8):")
        print(img_array)
    else:
        service.run_full_demo()


if __name__ == "__main__":
    main()
