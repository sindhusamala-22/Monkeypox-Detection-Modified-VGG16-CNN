from tkinter import messagebox
from tkinter import *
from tkinter import simpledialog
import tkinter
from tkinter import filedialog
import matplotlib.pyplot as plt
from tkinter.filedialog import askopenfilename
import numpy as np

from keras.utils import to_categorical
from keras.layers import  MaxPooling2D
from keras.layers import Dense, Dropout, Activation, Flatten
from keras.layers import Convolution2D
from keras.models import Sequential
from keras.models import model_from_json
import pickle
from sklearn.model_selection import train_test_split
from keras.applications import VGG16
from keras.applications.vgg16 import preprocess_input
import cv2
import os
from keras.layers import BatchNormalization
from keras.layers import Conv2D
from keras.optimizers import Adam

from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
import seaborn as sns
import webbrowser
from sklearn.metrics import roc_curve
from sklearn import metrics
import pandas as pd
import random
import tensorflow as tf

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

main = tkinter.Tk()
main.title("Monkeypox Detection using Modified VGG16 & Custom CNN Model") 
main.geometry("1300x1200")

global filename, cnn_model, X, X_vgg, Y
global X_train, X_val, X_test
global X_train_vgg, X_val_vgg, X_test_vgg
global y_train, y_val, y_test

filename = None



# Store performance metrics separately for each model
results = {}

labels = ['Normal', 'Monkeypox']

#function to return integer label for given plat disease name
def getID(name):
    index = 0
    for i in range(len(labels)):
        if labels[i] == name: #return integer ID as label for given plant disease name
            index = i
            break
    return index


def uploadDataset():
    global filename, cnn_model

    selected_folder = filedialog.askdirectory(initialdir=".")

    if not selected_folder:
        return

    filename = selected_folder
    # Clear previously loaded dataset arrays
    old_variables = [
        "X", "X_vgg", "Y",
        "X_train", "X_val", "X_test",
        "X_train_vgg", "X_val_vgg", "X_test_vgg",
        "y_train", "y_val", "y_test"
    ]

    for variable in old_variables:
        globals().pop(variable, None)

    results.clear()

    # Clear previously loaded CNN model
    if 'cnn_model' in globals():
        del cnn_model
    

    # Remove previously processed dataset and trained model files
    files_to_remove = [
    "model/X.txt.npy",
    "model/X_vgg.txt.npy",
    "model/Y.txt.npy"
    ]

    for file in files_to_remove:
        if os.path.exists(file):
            os.remove(file)

    text.delete('1.0', END)
    text.insert(END, filename + " loaded\n")



def preprocess():
    global filename, X, X_vgg, Y
    global X_train, X_val, X_test
    global y_train, y_val, y_test
    global X_train_vgg, X_val_vgg, X_test_vgg

    text.delete('1.0', END)

    if not filename:
        messagebox.showerror("Error", "Please upload the dataset first.")
        return

    os.makedirs("model", exist_ok=True)

    if os.path.exists("model/X.txt.npy") and \
        os.path.exists("model/X_vgg.txt.npy") and \
        os.path.exists("model/Y.txt.npy"):
        X = np.load("model/X.txt.npy")
        X_vgg = np.load("model/X_vgg.txt.npy")
        Y = np.load("model/Y.txt.npy")
        text.insert(END, "Existing processed dataset loaded.\n")

    else:
        X = []
        X_vgg = []
        Y = []

        for root, dirs, files in os.walk(filename):
            dirs.sort()

            class_name = os.path.basename(root)

            if class_name not in labels:
                continue

            for file in sorted(files):
                if file.lower() == "thumbs.db":
                    continue

                image_path = os.path.join(root, file)
                img = cv2.imread(image_path)

                if img is None:
                    print("Unable to read:", image_path)
                    continue

                img_32 = cv2.resize(img, (32, 32))
                img_224 = cv2.resize(img, (224, 224))

                X.append(img_32)
                X_vgg.append(img_224)
                Y.append(getID(class_name))

        X = np.asarray(X)
        X_vgg = np.asarray(X_vgg)
        Y = np.asarray(Y)

        if len(X) == 0:
            messagebox.showerror(
                "Error",
                "No valid images found. Check your dataset folders."
            )
            return

        np.save("model/X.txt", X)
        np.save("model/X_vgg.txt", X_vgg)
        np.save("model/Y.txt", Y)

    # Validate cached dataset dimensions
    if X.ndim != 4 or X.shape[1:] != (32, 32, 3):
        messagebox.showerror("Error", "Invalid Custom CNN image dimensions.")
        return

    if X_vgg.ndim != 4 or X_vgg.shape[1:] != (224, 224, 3):
        messagebox.showerror("Error", "Invalid VGG16 image dimensions.")
        return

    if len(X) != len(X_vgg) or len(X) != len(Y):
        messagebox.showerror("Error", "Image and label counts do not match.")
        return

    X = X.astype("float32") / 255.0

    unique_classes, class_counts = np.unique(Y, return_counts=True)

    if len(unique_classes) != 2 or np.min(class_counts) < 4:
        messagebox.showerror(
            "Error",
            "Both Normal and Monkeypox classes must contain at least 4 images."
        )
        return

    # Split 1: 70% training and 30% temporary data
    X_train, X_temp, X_train_vgg, X_temp_vgg, Y_train, Y_temp = train_test_split(
        X, X_vgg, Y,
        test_size=0.30,
        random_state=42,
        stratify=Y
    )

    # Split 2: 15% validation and 15% testing
    X_val, X_test, X_val_vgg, X_test_vgg, Y_val, Y_test = train_test_split(
        X_temp, X_temp_vgg, Y_temp,
        test_size=0.50,
        random_state=42,
        stratify=Y_temp
    )

    y_train = to_categorical(Y_train, num_classes=2)
    y_val = to_categorical(Y_val, num_classes=2)
    y_test = to_categorical(Y_test, num_classes=2)
    results.clear()

    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))

    text.insert(END, "Dataset preprocessing completed.\n\n")
    text.insert(END, "Total images: " + str(X.shape[0]) + "\n")
    text.insert(END, "Training images: " + str(X_train.shape[0]) + "\n")
    text.insert(END, "Validation images: " + str(X_val.shape[0]) + "\n")
    text.insert(END, "Testing images: " + str(X_test.shape[0]) + "\n\n")

    text.insert(END, "Class distribution:\n")
    for class_id, count in zip(unique_classes, class_counts):
        text.insert(END, labels[int(class_id)] + ": " + str(count) + "\n")

    text.insert(END, "\nFixed random state: 42\n")
    text.update_idletasks()

    # Display one processed test image
    test_image = (X_test[0] * 255).astype("uint8")
    cv2.imshow(
        "Processed Image",
        cv2.resize(test_image, (200, 200))
    )
    cv2.waitKey(0)
    cv2.destroyAllWindows()

       
def calculateMetrics(algorithm, predict, y_test, y_score):
    a = accuracy_score(y_test, predict) * 100
    p = precision_score(y_test, predict, average='macro') * 100
    r = recall_score(y_test, predict, average='macro') * 100
    f = f1_score(y_test, predict, average='macro') * 100

    # Calculate AUC using prediction probabilities
    fpr, tpr, _ = roc_curve(y_test, y_score, pos_label=1)
    auc = metrics.auc(fpr, tpr) * 100

    results[algorithm] = {
        "accuracy": a,
        "precision": p,
        "recall": r,
        "fscore": f,
        "auc": auc
    }

    text.insert(END, algorithm + " AUC  :  " + str(auc) + "\n")
    text.insert(END, algorithm + " Accuracy  :  " + str(a) + "\n")
    text.insert(END, algorithm + " Precision : " + str(p) + "\n")
    text.insert(END, algorithm + " Recall    :  " + str(r) + "\n")
    text.insert(END, algorithm + " FScore    :  " + str(f) + "\n\n")

    text.update_idletasks()

    conf_matrix = confusion_matrix(y_test, predict)

    plt.figure(figsize=(6, 6))
    ax = sns.heatmap(
        conf_matrix,
        xticklabels=labels,
        yticklabels=labels,
        annot=True,
        cmap="viridis",
        fmt="g"
    )
    ax.set_ylim([0, 2])
    plt.title(algorithm + " Confusion matrix")
    plt.ylabel('True class')
    plt.xlabel('Predicted class')
    plt.show()


def runVGG():
    global X_train_vgg, X_val_vgg, X_test_vgg
    global y_train, y_val, y_test

    if 'X_train_vgg' not in globals() or \
       'y_train' not in globals() or \
       'X_val_vgg' not in globals() or \
       'y_val' not in globals() or \
       'X_test_vgg' not in globals() or \
       'y_test' not in globals():
        messagebox.showerror("Error", "Please preprocess the dataset first.")
        return

    text.delete('1.0', END)

    # Apply VGG16 preprocessing to 224x224 images
    X_train_vgg_input = preprocess_input(X_train_vgg.astype("float32").copy())
    X_val_vgg_input = preprocess_input(X_val_vgg.astype("float32").copy())
    X_test_vgg_input = preprocess_input(X_test_vgg.astype("float32").copy())

    if os.path.exists('model/vgg_model.json') and os.path.exists('model/vgg_model_weights.h5'):
        with open('model/vgg_model.json', "r") as json_file:
            loaded_model_json = json_file.read()
            vgg = model_from_json(loaded_model_json)

        vgg.load_weights("model/vgg_model_weights.h5")

    else:
        # Load VGG16 with 224x224 input images
        vgg16 = VGG16(
            input_shape=X_train_vgg.shape[1:],
            include_top=False,
            weights="imagenet"
        )

        vgg16.trainable = False

        vgg = Sequential()
        vgg.add(vgg16)
        vgg.layers[0].trainable = False

        vgg.add(Convolution2D(32, (1, 1), activation='relu'))
        vgg.add(MaxPooling2D(pool_size=(2, 2)))
        vgg.add(Convolution2D(32, (1, 1), activation='relu'))
        vgg.add(MaxPooling2D(pool_size=(2, 2)))
        vgg.add(tf.keras.layers.GlobalAveragePooling2D())
        vgg.add(Dense(256, activation='relu'))
        vgg.add(Dense(y_train.shape[1], activation='softmax'))

        vgg.compile(
            optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )

        hist = vgg.fit(
            X_train_vgg_input,
            y_train,
            batch_size=16,
            epochs=10,
            shuffle=True,
            verbose=2,
            validation_data=(X_val_vgg_input, y_val)
        )

        vgg.save_weights('model/vgg_model_weights.h5')

        model_json = vgg.to_json()
        with open("model/vgg_model.json", "w") as json_file:
            json_file.write(model_json)

        with open('model/vgg_history.pckl', 'wb') as f:
            pickle.dump(hist.history, f)

    vgg.layers[0].trainable = False

    vgg.compile(
        optimizer='adam',
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    print(vgg.summary())

    predictions = vgg.predict(X_test_vgg_input)

    predicted_classes = np.argmax(predictions, axis=1)
    y_score = predictions[:, 1]
    testY = np.argmax(y_test, axis=1)

    calculateMetrics(
        "Modified VGG16",
        predicted_classes,
        testY,
        y_score
    )


def runCNN():
    global X_train, X_val, X_test
    global y_train, y_val, y_test, cnn_model

    if 'X_train' not in globals() or 'y_train' not in globals() or \
       'X_val' not in globals() or 'y_val' not in globals() or \
       'X_test' not in globals() or 'y_test' not in globals():
        messagebox.showerror("Error", "Please preprocess the dataset first.")
        return
    text.delete('1.0', END)

    if os.path.exists('model/model.json') and os.path.exists('model/model_weights.h5'):
        with open('model/model.json', "r") as json_file:
            loaded_model_json = json_file.read()
            cnn_model = model_from_json(loaded_model_json)

        cnn_model.load_weights("model/model_weights.h5")

    else:
        cnn_model = Sequential() #define CNN custom model with multiple layers and in this custom CNN we are not using VGG16
        #defining cnn layer with 32 filters and kernel matrix size as 3 X 3
        cnn_model.add(Conv2D(32, (3, 3), padding="same",input_shape=(X_train.shape[1], X_train.shape[2], X_train.shape[3])))
        cnn_model.add(Activation("relu"))
        cnn_model.add(BatchNormalization(axis=3))
        cnn_model.add(MaxPooling2D(pool_size=(3, 3))) #max pooling collected filtered image pixels from previous CNN layer
        cnn_model.add(Dropout(0.25))
        cnn_model.add(Conv2D(64, (3, 3), padding="same")) #another CNN layer to refilter images pixles so de define multiple layers to filter image data
        cnn_model.add(Activation("relu"))
        cnn_model.add(BatchNormalization(axis=3))
        cnn_model.add(Conv2D(64, (3, 3), padding="same"))
        cnn_model.add(Activation("relu"))
        cnn_model.add(BatchNormalization(axis=3))
        cnn_model.add(MaxPooling2D(pool_size=(2, 2)))
        cnn_model.add(Dropout(0.25))
        cnn_model.add(Conv2D(128, (3, 3), padding="same"))
        cnn_model.add(Activation("relu"))
        cnn_model.add(BatchNormalization(axis=3))
        cnn_model.add(Conv2D(128, (3, 3), padding="same"))
        cnn_model.add(Activation("relu"))
        cnn_model.add(BatchNormalization(axis=3))
        cnn_model.add(MaxPooling2D(pool_size=(2, 2)))
        cnn_model.add(Dropout(0.25))
        cnn_model.add(Flatten())
        cnn_model.add(Dense(1024))
        cnn_model.add(Activation("relu"))
        cnn_model.add(BatchNormalization())
        cnn_model.add(Dropout(0.5))
        cnn_model.add(Dense(y_train.shape[1]))
        cnn_model.add(Activation("softmax"))    
        cnn_model.compile(optimizer = 'adam', loss = 'categorical_crossentropy', metrics = ['accuracy']) #compile the model
        hist = cnn_model.fit(X_train, y_train, batch_size=16, epochs=10, shuffle=True, verbose=2, validation_data=(X_val, y_val)) #start traing model
        cnn_model.save_weights('model/model_weights.h5')            
        model_json = cnn_model.to_json()
        with open("model/model.json", "w") as json_file:
            json_file.write(model_json)
        json_file.close()    
        f = open('model/history.pckl', 'wb')
        pickle.dump(hist.history, f)
        f.close()
    print(cnn_model.summary())
    # Get prediction probabilities
    predictions = cnn_model.predict(X_test)

    # Convert probabilities into predicted class labels
    predicted_classes = np.argmax(predictions, axis=1)

    # Extract Monkeypox probabilities (class 1)
    y_score = predictions[:, 1]

    testY = np.argmax(y_test, axis=1)

    calculateMetrics(
        "Custom CNN",
        predicted_classes,
        testY,
        y_score
    )    



def graph():
    # Check whether both models have been evaluated
    if "Modified VGG16" not in results or "Custom CNN" not in results:
        messagebox.showerror(
            "Error",
            "Please run both VGG16 and Custom CNN algorithms first."
        )
        return

    vgg = results["Modified VGG16"]
    cnn = results["Custom CNN"]

    # Create HTML comparison table
    output = """
    <html>
    <body>
    <table align='center' border='1'>
    <tr>
        <th>Algorithm Name</th>
        <th>Accuracy</th>
        <th>Precision</th>
        <th>Recall</th>
        <th>FScore</th>
        <th>AUC</th>
    </tr>
    """

    for name, data in [
        ("Modified VGG16", vgg),
        ("Custom CNN", cnn)
    ]:
        output += (
            "<tr>"
            f"<td>{name}</td>"
            f"<td>{data['accuracy']:.2f}</td>"
            f"<td>{data['precision']:.2f}</td>"
            f"<td>{data['recall']:.2f}</td>"
            f"<td>{data['fscore']:.2f}</td>"
            f"<td>{data['auc']:.2f}</td>"
            "</tr>"
        )

    output += "</table></body></html>"

    with open("table.html", "w") as f:
        f.write(output)

    webbrowser.open("table.html", new=2)

    # Create comparison graph
    df = pd.DataFrame([
        ["Modified VGG16", "Precision", vgg["precision"]],
        ["Modified VGG16", "Recall", vgg["recall"]],
        ["Modified VGG16", "F1 Score", vgg["fscore"]],
        ["Modified VGG16", "Accuracy", vgg["accuracy"]],

        ["Custom CNN", "Precision", cnn["precision"]],
        ["Custom CNN", "Recall", cnn["recall"]],
        ["Custom CNN", "F1 Score", cnn["fscore"]],
        ["Custom CNN", "Accuracy", cnn["accuracy"]]
    ], columns=["Algorithms", "Performance Output", "Value"])

    df.pivot(
        index="Algorithms",
        columns="Performance Output",
        values="Value"
    ).plot(kind="bar")

    plt.ylabel("Performance (%)")
    plt.title("VGG16 vs Custom CNN Performance Comparison")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.show()



def predict():
    global cnn_model

    text.delete('1.0', END)

    if 'cnn_model' not in globals():
        messagebox.showerror(
            "Error",
            "Please run the Custom CNN Algorithm first."
        )
        return

    filename = filedialog.askopenfilename(
        initialdir="testImages",
        filetypes=[
            ("Image Files", "*.jpg *.jpeg *.png *.bmp")
        ]
    )

    if not filename:
        return

    image = cv2.imread(filename)

    if image is None:
        messagebox.showerror(
            "Error",
            "Unable to read the selected image."
        )
        return

    img = cv2.resize(image, (32, 32))
    img = img.astype('float32') / 255.0
    img = np.expand_dims(img, axis=0)

    preds = cnn_model.predict(img, verbose=0)

    predicted_class = np.argmax(preds[0])
    score = np.max(preds[0]) * 100

    display_img = cv2.resize(image, (600, 400))

    cv2.putText(
        display_img,
        'Result: ' + labels[predicted_class],
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    cv2.putText(
        display_img,
        'Confidence: {:.2f}%'.format(score),
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 0, 0),
        2
    )

    cv2.imshow("Monkeypox Detection Result", display_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    text.insert(
        END,
        "Predicted Class: " + labels[predicted_class] + "\n"
    )
    text.insert(
        END,
        "Model Confidence: {:.2f}%".format(score)
    )


font = ('times', 16, 'bold')
title = Label(main, text='Monkeypox Detection using Modified VGG16 & Custom CNN Model')
title.config(bg='firebrick4', fg='dodger blue')  
title.config(font=font)           
title.config(height=3, width=120)       
title.place(x=0,y=5)

font1 = ('times', 12, 'bold')
text=Text(main,height=20,width=150)
scroll=Scrollbar(text)
text.configure(yscrollcommand=scroll.set)
text.place(x=50,y=120)
text.config(font=font1)


font1 = ('times', 13, 'bold')
uploadButton = Button(main, text="Upload Monkeypox Dataset", command=uploadDataset, bg='#ffb3fe')
uploadButton.place(x=50,y=550)
uploadButton.config(font=font1)  

processButton = Button(main, text="Preprocess Dataset", command=preprocess, bg='#ffb3fe')
processButton.place(x=340,y=550)
processButton.config(font=font1) 

vggButton1 = Button(main, text="Run VGG16 Algorithm", command=runVGG, bg='#ffb3fe')
vggButton1.place(x=570,y=550)
vggButton1.config(font=font1) 

cnnButton = Button(main, text="Run Custom CNN Algorithm", command=runCNN, bg='#ffb3fe')
cnnButton.place(x=50,y=600)
cnnButton.config(font=font1) 

graphButton = Button(main, text="Comparison Graph", command=graph, bg='#ffb3fe')
graphButton.place(x=340,y=600)
graphButton.config(font=font1) 

predictButton = Button(main, text="Predict Disease from Test Image", command=predict, bg='#ffb3fe')
predictButton.place(x=570,y=600)
predictButton.config(font=font1) 

main.config(bg='LightSalmon3')
main.mainloop()