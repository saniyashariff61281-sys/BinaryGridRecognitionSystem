import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    blur = cv2.GaussianBlur(gray,(5,5),0)

    edges = cv2.Canny(blur,50,150)

    contours,_ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    biggest = None
    max_area = 0

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area > 5000:

            peri = cv2.arcLength(cnt,True)

            approx = cv2.approxPolyDP(
                cnt,
                0.02*peri,
                True
            )

            if len(approx)==4 and area>max_area:
                biggest = approx
                max_area = area

    if biggest is not None:

        pts = biggest.reshape(4,2)

        pts = np.float32(pts)

        width = 400
        height = 400

        dst = np.float32([
            [0,0],
            [width,0],
            [0,height],
            [width,height]
        ])

        matrix = cv2.getPerspectiveTransform(
            pts,
            dst
        )

        warped = cv2.warpPerspective(
            frame,
            matrix,
            (width,height)
        )

        cv2.imshow("Warped Card", warped)

    cv2.imshow("Camera", frame)

    if cv2.waitKey(1)==27:
        break

cap.release()
cv2.destroyAllWindows()