import cv2
import os
from datetime import datetime

SAVE_DIR = r"E:\DataForge\输出\标定1"


def find_usb_camera():
    """优先返回 USB 摄像头索引，找不到则回退到索引 0。"""
    for index in range(1, 5):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.release()
            return index
    return 0

def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    camera_index = find_usb_camera()
    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 848)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 530)

    if not cap.isOpened():
        print(f"无法打开摄像头（索引 {camera_index}），请检查 USB 连接")
        return

    print(f"摄像头已启动（索引 {camera_index}） | 空格键拍照 | ESC 退出")

    cont = 1
    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法获取画面，已断开")
            break

        cv2.imshow("拍照预览 | SPACE 拍照 | ESC 退出", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == 27:  # ESC
            break
        elif key == 32:  # 空格
            # timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            timestamp = cont
            save_path = os.path.join(SAVE_DIR, f"{timestamp}.png")
            _, buf = cv2.imencode('.png', frame)
            with open(save_path, 'wb') as f:
                f.write(buf.tobytes())
            print(f"已保存: {save_path}")
            cont += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
