import tkinter as tk
from tkinter import messagebox
import joblib

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def predict_message():
    msg = entry_text.get("1.0", tk.END).strip()
    if not msg:
        messagebox.showwarning("Input Error", "Please enter a message to check.")
        return
    
    data = vectorizer.transform([msg])
    prediction = model.predict(data)[0]
    
    if prediction == "spam":
        result_label.config(text="🚨 SPAM MESSAGE", fg="red")
    else:
        result_label.config(text="✅ HAM (Not Spam)", fg="green")

root = tk.Tk()
root.title("📧 Spam Email Detector")
root.geometry("500x400")
root.resizable(False, False)

window_width = 500
window_height = 400
screen_width = root.winfo_screenwidth()
screen_height = root.winfo_screenheight()
x_cordinate = int((screen_width/2) - (window_width/2))
y_cordinate = int((screen_height/2) - (window_height/2))
root.geometry(f"{window_width}x{window_height}+{x_cordinate}+{y_cordinate}")

title_label = tk.Label(root, text="Spam Email Detector", font=("Arial", 18, "bold"), fg="#333")
title_label.pack(pady=15)

entry_text = tk.Text(root, height=8, width=50, font=("Arial", 12), wrap="word", bd=2, relief="solid")
entry_text.pack(pady=10)

predict_btn = tk.Button(root, text="Check Message", font=("Arial", 12, "bold"), bg="#4CAF50", fg="white",
                        activebackground="#45a049", activeforeground="white", padx=10, pady=5, command=predict_message)
predict_btn.pack(pady=10)

result_label = tk.Label(root, text="", font=("Arial", 14, "bold"))
result_label.pack(pady=20)

footer_label = tk.Label(root, text="Created by Suhani", font=("Arial", 10), fg="gray")
footer_label.pack(side="bottom", pady=5)

root.mainloop()
