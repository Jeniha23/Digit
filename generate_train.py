import cv2
import numpy as np
import os

# SETTINGS

SAVE_TYPE = "train"          # train or test
CURRENT_DIGIT = 0            # Start from digit 0
TOTAL_IMAGES = 60           # Images per digit

IMAGE_SIZE = 400             # Drawing canvas

# Get member name
MEMBER_NAME = input("Enter member name (e.g., member1): ").strip()

# Dataset path
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

# Create folders

for split in ["train", "test"]:
    for d in range(10):
        os.makedirs(
            os.path.join(
                DATASET_DIR,
                split,
                MEMBER_NAME,
                str(d)
            ),
            exist_ok=True
        )

# Canvas

canvas = np.ones((IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8) * 255

drawing = False

count = 0


# Mouse Drawing

def draw(event, x, y, flags, param):

    global drawing, canvas

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True

    elif event == cv2.EVENT_MOUSEMOVE:

        if drawing:

            cv2.circle(
                canvas,
                (x, y),
                10,
                0,
                -1
            )

    elif event == cv2.EVENT_LBUTTONUP:

        drawing = False


cv2.namedWindow("Draw Digit")
cv2.setMouseCallback("Draw Digit", draw)

# Main Loop

while True:

    display = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    cv2.putText(
        display,
        f"Digit : {CURRENT_DIGIT}",
        (10,30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0,0,255),
        2
    )

    cv2.putText(
        display,
        f"Saved : {count}/{TOTAL_IMAGES}",
        (10,60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255,0,0),
        2
    )

    cv2.putText(
        display,
        "Draw -> Press S to Save",
        (10,95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0,150,0),
        2
    )

    cv2.putText(
        display,
        "C=Clear  N=Next Digit  ESC=Exit",
        (10,125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (100,100,100),
        2
    )

    cv2.imshow("Draw Digit", display)

    key = cv2.waitKey(1)

    # Clear
    if key == ord("c"):

        canvas[:] = 255

    # Save
    elif key == ord("s"):

        img = cv2.bitwise_not(canvas)

        coords = cv2.findNonZero(img)

        if coords is None:
            print("Nothing drawn.")
            continue

        x, y, w, h = cv2.boundingRect(coords)

        digit = img[y:y+h, x:x+w]

        # Preserve aspect ratio
        if h > w:

            new_h = 20
            new_w = int(w * 20 / h)

        else:

            new_w = 20
            new_h = int(h * 20 / w)

        digit = cv2.resize(
            digit,
            (new_w, new_h)
        )

        final = np.zeros((28,28), dtype=np.uint8)

        xoff = (28-new_w)//2
        yoff = (28-new_h)//2

        final[
            yoff:yoff+new_h,
            xoff:xoff+new_w
        ] = digit

        folder = os.path.join(
            DATASET_DIR,
            SAVE_TYPE,
            MEMBER_NAME,
            str(CURRENT_DIGIT)
        )

        filename = os.path.join(
            folder,
            f"{count}.png"
        )

        cv2.imwrite(
            filename,
            final
        )

        print("Saved :", filename)

        count += 1

        canvas[:] = 255

        if count >= TOTAL_IMAGES:

            print("\nCompleted Digit", CURRENT_DIGIT)

            CURRENT_DIGIT += 1

            count = 0

            if CURRENT_DIGIT > 9:

                print("\nDataset Completed!")

                break

    # Next digit manually
    elif key == ord("n"):

        CURRENT_DIGIT += 1
        count = 0
        canvas[:] = 255

        if CURRENT_DIGIT > 9:
            CURRENT_DIGIT = 9

    # Exit
    elif key == 27:
        break

cv2.destroyAllWindows()