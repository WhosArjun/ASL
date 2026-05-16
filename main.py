import tkinter as tk
from app import HandSignApp

if __name__ == "__main__":
    root = tk.Tk()
    app  = HandSignApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
if __name__ == "__main__":
    root = tk.Tk()
    app  = HandSignApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()