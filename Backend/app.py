import os
import datetime
from datetime import date
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
from flask import Flask, render_template, request, redirect, url_for, session, flash, send_from_directory, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask import get_flashed_messages

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

BT_MODEL_PATH = os.path.join(BASE_DIR, "b_tumor_model.h5")
ALZ_MODEL_PATH = os.path.join(BASE_DIR, "alzheimer_model.h5")

try:
    bt_model = tf.keras.models.load_model(BT_MODEL_PATH, compile=False)
    print("Loaded bt_model successfully")
except Exception as e:
    print(f"Failed to load bt_model: {e}")
    bt_model = None

try:
    alz_model = tf.keras.models.load_model(ALZ_MODEL_PATH, compile=False)
    print("Loaded alz_model successfully")
except Exception as e:
    print(f"Failed to load alz_model: {e}")
    alz_model = None

class_names = ['glioma', 'meningioma', 'notumor', 'pituitary']

app = Flask(__name__,
            template_folder=os.path.join(BASE_DIR, '../Frontend/templates'),
            static_folder=os.path.join(BASE_DIR, '../Frontend/static'),
            static_url_path='/static')

app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///' + os.path.join(BASE_DIR, 'db.sqlite3')
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['MEDIA_FOLDER'] = os.path.join(BASE_DIR, 'media')
app.secret_key = 'u-+la8kkls09@x@-9r3gk3v4sz$2j+#5(+lr9foxb^o*^5r=!b'

db = SQLAlchemy(app)

# Database Models
class AdminDetails(db.Model):
    __tablename__ = 'Admin_Details'
    id = db.Column(db.Integer, primary_key=True)
    Username = db.Column(db.String(100), nullable=False)
    Password = db.Column(db.String(100), nullable=False)

class UserDetails(db.Model):
    __tablename__ = 'User_details'
    id = db.Column(db.Integer, primary_key=True)
    FirstName = db.Column(db.String(100), nullable=False)
    LastName = db.Column(db.String(100), nullable=False)
    Username = db.Column(db.String(100), nullable=False)
    Email = db.Column(db.String(100), nullable=False)
    Password = db.Column(db.String(100), nullable=False)
    mobile = db.Column(db.String(100), nullable=False)
    Address = db.Column(db.String(100), nullable=False)
    City = db.Column(db.String(100), nullable=False)
    State = db.Column(db.String(100), nullable=False)
    ExpiryDate = db.Column(db.Date, nullable=False)
    ChatStatus = db.Column(db.String(20), nullable=False)
    CreditCard = db.Column(db.String(16), nullable=False)
    Expiry = db.Column(db.String(20), nullable=False)
    Cvv = db.Column(db.String(3), nullable=False)

class StylishDetails(db.Model):
    __tablename__ = 'Stylish_details'
    id = db.Column(db.Integer, primary_key=True)
    Name = db.Column(db.String(500), nullable=False)
    Contact = db.Column(db.String(500), nullable=False)
    Address = db.Column(db.String(500), nullable=False)
    Email = db.Column(db.String(500), nullable=False)
    Password = db.Column(db.String(500), nullable=False)
    Image1 = db.Column(db.String(100), nullable=False)
    Image2 = db.Column(db.String(100), nullable=False)
    Image3 = db.Column(db.String(100), nullable=False)
    Image4 = db.Column(db.String(100), nullable=False)
    Image5 = db.Column(db.String(100), nullable=False)
    Status = db.Column(db.String(500), nullable=False)
    Speciality = db.Column(db.String(500), nullable=False)
    Username = db.Column(db.String(500), nullable=False)
    Confidence = db.Column(db.Float, nullable=True)
    Prediction = db.Column(db.String(100), nullable=True)

class Subscription(db.Model):
    __tablename__ = 'Subscriptions'
    id = db.Column(db.Integer, primary_key=True)
    halfyear = db.Column(db.Integer, nullable=False)
    year = db.Column(db.Integer, nullable=False)

class ChatDetails(db.Model):
    __tablename__ = 'Chat_details'
    id = db.Column(db.Integer, primary_key=True)
    Type = db.Column(db.String(100), nullable=False)
    MsgFrom = db.Column(db.String(100), nullable=False)
    Context = db.Column(db.String(100), nullable=False)
    ContextImage = db.Column(db.Text, nullable=False)
    Uid = db.Column(db.String(100), nullable=False)
    Sid = db.Column(db.String(100), nullable=False)
    Datetime = db.Column(db.DateTime, nullable=False)

# Context processor for templates
@app.context_processor
def inject_compatibility():
    from flask import request
    request.session = session
    
    flashed = get_flashed_messages(with_categories=True)
    class MessageWrapper:
        def __init__(self, category, text):
            self.tags = category or 'info'
            self.text = text
        def __str__(self):
            return self.text
    messages_list = [MessageWrapper(cat, msg) for cat, msg in flashed]
    
    return dict(request=request, messages=messages_list)

@app.route('/media/<path:filename>')
def serve_media(filename):
    return send_from_directory(app.config['MEDIA_FOLDER'], filename)

@app.route('/')
def home():
    return render_template('home.html')

@app.route('/about/')
def about():
    return render_template('about.html')

@app.route('/Admin_login/', methods=['GET', 'POST'])
def Admin_login():
    if request.method == 'POST':
        Username = request.form['Username']
        password = request.form['password']
        admin = AdminDetails.query.filter_by(Username=Username, Password=password).first()
        if admin:
            session['type_id'] = 'Admin'
            session['username'] = Username
            session['login'] = 'Yes'
            return redirect(url_for('home'))
        else:
            flash('Invalid Credentials', 'info')
            return redirect(url_for('Admin_login'))
    return render_template('Admin_login.html')

@app.route('/Stylish_login/', methods=['GET', 'POST'])
def Stylish_login():
    if request.method == 'POST':
        Username = request.form['Username']
        password = request.form['password']
        sty = StylishDetails.query.filter_by(Username=Username, Password=password, Status='Confirmed').first()
        if sty:
            session['Stylish_id'] = str(sty.id)
            session['type_id'] = 'Stylish'
            session['username'] = Username
            session['login'] = 'Yes'
            return redirect(url_for('home'))
        else:
            flash('Invalid Credentials', 'info')
            return redirect(url_for('Stylish_login'))
    return render_template('Stylish_login.html')

@app.route('/User_login/', methods=['GET', 'POST'])
def User_login():
    if request.method == 'POST':
        Username = request.form['Username']
        password = request.form['password']
        user = UserDetails.query.filter_by(Username=Username, Password=password).first()
        if user:
            ExpiryDate = user.ExpiryDate
            curr_date = date.today()
            
            delta = ExpiryDate - curr_date
            diff = delta.days
            
            if diff > 0:
                session['User_id'] = str(user.id)
                session['type_id'] = 'User'
                session['username'] = Username
                session['login'] = 'Yes'
                
                user.ChatStatus = 'Online'
                db.session.commit()
                return redirect(url_for('home'))
            else:
                flash('You Subscriptions is over', 'info')
                return redirect(url_for('User_login'))
        else:
            flash('Invalid Credentials', 'info')
            return redirect(url_for('User_login'))
    return render_template('User_login.html')

@app.route('/Register/', methods=['GET', 'POST'])
def Register():
    if request.method == 'POST':
        first_name = request.form['first_name']
        last_name = request.form['last_name']
        Username = request.form['Username']
        Email = request.form['Email']
        Mobile = request.form['Mobile']
        Password = request.form['Password']
        Address = request.form['Address']
        State = request.form['State']
        City = request.form['City']
        CreditCard = request.form['CreditCard']
        MM = request.form['MM']
        YYYY = request.form['YYYY']
        
        CCExpiry = MM + "/" + YYYY
        Cvv = request.form['Cvv']
        
        Expiry_date = date.today() + datetime.timedelta(days=30)
        
        if UserDetails.query.filter_by(Username=Username).first():
            flash('Username taken', 'info')
            return redirect(url_for('Register'))
        elif UserDetails.query.filter_by(Email=Email).first():
            flash('Email Id taken', 'info')
            return redirect(url_for('Register'))
        else:
            new_user = UserDetails(
                FirstName=first_name,
                LastName=last_name,
                Username=Username,
                Email=Email,
                mobile=Mobile,
                Password=Password,
                Address=Address,
                State=State,
                City=City,
                CreditCard=CreditCard,
                Expiry=CCExpiry,
                Cvv=Cvv,
                ExpiryDate=Expiry_date,
                ChatStatus='Offline'
            )
            db.session.add(new_user)
            db.session.commit()
            
            flash('Registration Done Successful', 'info')
            return redirect(url_for('Register'))
    return render_template('register.html')

def save_file(file):
    if not file:
        return ""
    dest_dir = os.path.join(app.config['MEDIA_FOLDER'], 'img', 'images')
    os.makedirs(dest_dir, exist_ok=True)
    filename = file.filename
    filepath = os.path.join(dest_dir, filename)
    file.save(filepath)
    return f"img/images/{filename}"

@app.route('/StylishRegister/', methods=['GET', 'POST'])
def StylishRegister():
    if request.method == 'POST':
        name = request.form['name']
        contact = request.form['contact']
        emailid = request.form['emailid']
        Username = request.form['Username']
        Password = request.form['Password']
        Address = request.form['Address']
        
        Image1 = request.files.get('Image1')
        Image2 = request.files.get('Image2')
        Image3 = request.files.get('Image3')
        Image4 = request.files.get('Image4')
        Image5 = request.files.get('Image5')
        
        Speciality = request.form['Speciality']
        
        if StylishDetails.query.filter_by(Username=Username).first():
            flash('Username taken', 'info')
            return redirect(url_for('StylishRegister'))
        elif StylishDetails.query.filter_by(Email=emailid).first():
            flash('Email Id taken', 'info')
            return redirect(url_for('StylishRegister'))
        else:
            path1 = save_file(Image1)
            path2 = save_file(Image2)
            path3 = save_file(Image3)
            path4 = save_file(Image4)
            path5 = save_file(Image5)
            
            img_full_path = os.path.join(app.config['MEDIA_FOLDER'], path1)
            img = cv2.imread(img_full_path)
            if img is None:
                return "Image not found."
            
            img = cv2.resize(img, (224, 224))
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            img_array = np.array(img, dtype=np.float32)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)
            
            img_tensor = tf.convert_to_tensor(img_array, dtype=tf.float32)
            
            prediction_probs = bt_model.predict(img_tensor)[0]
            predicted_class = class_names[np.argmax(prediction_probs)]
            confidence = float(np.max(prediction_probs))
            
            if predicted_class == "glioma":
                result_text = "glioma tumor"
                symptoms = "Headache, nausea, memory loss..."
                solution = "Chemotherapy or surgery"
            elif predicted_class == "meningioma":
                result_text = "meningioma tumor"
                symptoms = "Hearing loss, seizures..."
                solution = "Surgery recommended"
            elif predicted_class == "notumor":
                result_text = "no tumor"
                symptoms = "No tumor detected"
                solution = "No treatment required"
            elif predicted_class == "pituitary":
                result_text = "pituitary tumor"
                symptoms = "Vision changes, headaches, hormone changes..."
                solution = "Surgery or medication recommended"
            else:
                result_text = "Unknown result"
                symptoms = "Unknown condition"
                solution = "Needs further review"
            
            new_stylish = StylishDetails(
                Name=name,
                Contact=contact,
                Address=symptoms,
                Email=emailid,
                Username=Username,
                Password=Password,
                Image1=path1,
                Image2=path2,
                Image3=path3,
                Image4=path4,
                Image5=path5,
                Status='Pending',
                Speciality=solution,
                Confidence=confidence,
                Prediction=result_text
            )
            db.session.add(new_stylish)
            db.session.commit()
            
            flash('Details filled! See your results in the admin page!', 'info')
            return redirect(url_for('StylishRegister'))
            
    return render_template('StylishRegister.html')

@app.route('/StylishRegister_blue/', methods=['GET', 'POST'])
def StylishRegister_blue():
    if request.method == 'POST':
        name = request.form['name']
        contact = request.form['contact']
        emailid = request.form['emailid']
        Username = request.form['Username']
        Password = request.form['Password']
        Address = request.form['Address']
        
        Image1 = request.files.get('Image1')
        Image2 = request.files.get('Image2')
        Image3 = request.files.get('Image3')
        Image4 = request.files.get('Image4')
        Image5 = request.files.get('Image5')
        
        Speciality = request.form['Speciality']
        
        if StylishDetails.query.filter_by(Username=Username).first():
            flash('Username taken', 'info')
            return redirect(url_for('StylishRegister_blue'))
        elif StylishDetails.query.filter_by(Email=emailid).first():
            flash('Email Id taken', 'info')
            return redirect(url_for('StylishRegister_blue'))
        else:
            path1 = save_file(Image1)
            path2 = save_file(Image2)
            path3 = save_file(Image3)
            path4 = save_file(Image4)
            path5 = save_file(Image5)
            
            img_full_path = os.path.join(app.config['MEDIA_FOLDER'], path1)
            
            confidence = None
            try:
                img = cv2.imread(img_full_path)
                img = cv2.resize(img, (224, 224))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img_array = np.array(img, dtype=np.float32)
                img_array = np.expand_dims(img_array, axis=0)
                img_tensor = preprocess_input(img_array)
                
                result = alz_model.predict(img_tensor)[0]
                alzheimer_classes = ["Mild Demented", "Moderate Demented", "Non Demented", "Very Mild Demented"]
                predicted_class_idx = np.argmax(result)
                a = alzheimer_classes[predicted_class_idx]
                confidence = float(np.max(result))
            except Exception as e:
                print(f"Error during prediction: {e}")
                a = "Error"
                
            if a == "Mild Demented":
                symptoms = "Early-stage memory loss, misplacing items, trouble with complex tasks."
                solution = "Consult a neurologist for early intervention or medication."
            elif a == "Moderate Demented":
                symptoms = "Significant confusion, changes in sleep patterns, needing help with daily activities."
                solution = "Requires comprehensive care planning and prescribed disease-modifying therapies."
            elif a == "Very Mild Demented":
                symptoms = "Slight forgetfulness that might be mistaken for normal aging."
                solution = "Monitor closely, maintain a healthy lifestyle, and consider follow-up cognitive tests."
            elif a == "Non Demented":
                symptoms = "No problems detected"
                solution = "Stay healthy and stay safe!"
            else:
                symptoms = "Prediction failed due to an error processing the image."
                solution = "Please check the uploaded image and try again."
                
            new_stylish = StylishDetails(
                Name=name,
                Contact=contact,
                Address=symptoms,
                Email=emailid,
                Username=Username,
                Password=Password,
                Image1=path1,
                Image2=path2,
                Image3=path3,
                Image4=path4,
                Image5=path5,
                Status='Pending',
                Speciality=solution,
                Confidence=confidence,
                Prediction=a
            )
            db.session.add(new_stylish)
            db.session.commit()
            
            flash('Details filled! See your results in the admin page!', 'info')
            return redirect(url_for('StylishRegister_blue'))
            
    return render_template('StylishRegister_blue.html')

@app.route('/StylishRegister_green/', methods=['GET', 'POST'])
def StylishRegister_green():
    if request.method == 'POST':
        namess = request.form['name']
        contactss = request.form['contact']
        emailidss = request.form['emailid']
        Usernamess = request.form['Username']
        Passwordss = request.form['Password']
        Addressss = request.form['Address']
        
        Image1ss = request.files.get('Image1')
        Image2ss = request.files.get('Image2')
        Image3ss = request.files.get('Image3')
        Image4ss = request.files.get('Image4')
        Image5ss = request.files.get('Image5')
        
        Specialityss = request.form['Speciality']
        
        if StylishDetails.query.filter_by(Username=Usernamess).first():
            flash('Username taken', 'info')
            return redirect(url_for('StylishRegister_green'))
        elif StylishDetails.query.filter_by(Email=emailidss).first():
            flash('Email Id taken', 'info')
            return redirect(url_for('StylishRegister_green'))
        else:
            path1 = save_file(Image1ss)
            path2 = save_file(Image2ss)
            path3 = save_file(Image3ss)
            path4 = save_file(Image4ss)
            path5 = save_file(Image5ss)
            
            img_full_path = os.path.join(app.config['MEDIA_FOLDER'], path1)
            
            def nothing(x):
                pass
                
            cv2.namedWindow("Tracking")
            cv2.createTrackbar("LH", "Tracking", 16, 16, nothing)
            cv2.createTrackbar("LS", "Tracking", 102, 102, nothing)
            cv2.createTrackbar("LV", "Tracking", 0, 0, nothing)
            cv2.createTrackbar("UH", "Tracking", 82, 82, nothing)
            cv2.createTrackbar("US", "Tracking", 255, 255, nothing)
            cv2.createTrackbar("UV", "Tracking", 241, 241, nothing)
            
            while True:
                frame = cv2.imread(img_full_path)
                if frame is None:
                    break
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                
                l_h = cv2.getTrackbarPos("LH", "Tracking")
                l_s = cv2.getTrackbarPos("LS", "Tracking")
                l_v = cv2.getTrackbarPos("LV", "Tracking")
                
                u_h = cv2.getTrackbarPos("UH", "Tracking")
                u_s = cv2.getTrackbarPos("US", "Tracking")
                u_v = cv2.getTrackbarPos("UV", "Tracking")
                
                l_b = np.array([l_h, l_s, l_v])
                u_b = np.array([u_h, u_s, u_v])
                
                mask = cv2.inRange(hsv, l_b, u_b)
                res = cv2.bitwise_and(frame, frame, mask=mask)
                
                cv2.imshow("frame", frame)
                cv2.imshow("mask", mask)
                cv2.imshow("res", res)
                
                key = cv2.waitKey(1)
                if key == 27:
                    break
                    
            cv2.destroyAllWindows()
            
            new_stylish = StylishDetails(
                Name=namess,
                Contact=contactss,
                Address=Addressss,
                Email=Usernamess + "'s image has been detected with GREEN color ",
                Username=Usernamess,
                Password=Passwordss,
                Image1=path1,
                Image2=path2,
                Image3=path3,
                Image4=path4,
                Image5=path5,
                Status='Pending',
                Speciality=Specialityss,
                Confidence=None,
                Prediction=None
            )
            db.session.add(new_stylish)
            db.session.commit()
            
            flash('Details filled! See your results in the admin page!', 'info')
            return redirect(url_for('StylishRegister_green'))
            
    return render_template('StylishRegister_green.html')

@app.route('/logout/')
def logout():
    type_id = session.get('type_id')
    if type_id == 'User':
        uid = session.get('User_id')
        user = UserDetails.query.get(uid)
        if user:
            user.ChatStatus = 'Offline'
            db.session.commit()
    elif type_id == 'Stylish':
        uid = session.get('Stylish_id')
        user = UserDetails.query.get(uid)
        if user:
            user.ChatStatus = 'Offline'
            db.session.commit()
            
    session.clear()
    return redirect(url_for('home'))

@app.route('/ViewUsers/', methods=['GET', 'POST'])
def ViewUsers():
    if request.method == 'POST':
        return redirect(url_for('ViewUsers'))
    users = UserDetails.query.all()
    return render_template('ViewUsers.html', users=users)

@app.route('/Stylish_Chat/', methods=['GET', 'POST'])
def Stylish_Chat():
    if request.method == 'POST':
        return redirect(url_for('Stylish_Chat'))
    Sid = session.get('Stylish_id')
    uids = [c.Uid for c in ChatDetails.query.filter_by(Sid=Sid).all()]
    users = UserDetails.query.filter(UserDetails.ChatStatus == 'Online', UserDetails.id.in_(uids)).all()
    return render_template('Stylish_Chat.html', users=users)

@app.route('/User_Chat/', methods=['GET', 'POST'])
def User_Chat():
    if request.method == 'POST':
        return redirect(url_for('User_Chat'))
    sty = StylishDetails.query.all()
    return render_template('User_Chat.html', sty=sty)

@app.route('/MyDetails/', methods=['GET', 'POST'])
def MyDetails():
    if request.method == 'POST':
        return redirect(url_for('MyDetails'))
    uid = session.get('User_id')
    user = UserDetails.query.get(uid)
    users = [user] if user else []
    
    ans = "No"
    if user:
        ExpiryDate = user.ExpiryDate
        curr_date = date.today()
        delta = ExpiryDate - curr_date
        diff = delta.days
        if diff <= 5:
            ans = "Yes"
            
    return render_template('MyDetails.html', users=users, ans=ans)

@app.route('/UpdateSubscription/', methods=['POST'])
def UpdateSubscription():
    UserId = request.form['UserId']
    user = UserDetails.query.get(UserId)
    if user:
        Package = request.form['Package']
        CCNumber = request.form['CCNumber']
        Month = request.form['Month']
        Year = request.form['Year']
        Cvv = request.form['Cvv']
        
        CCExpiry = Month + "/" + Year
        
        if Package == "Half Yearly":
            count = 182
        elif Package == "Yearly":
            count = 365
        else:
            count = 0
            
        ExpiryDate = user.ExpiryDate
        new_expiry = ExpiryDate + datetime.timedelta(days=count)
        
        if user.CreditCard == CCNumber and user.Cvv == Cvv and user.Expiry == CCExpiry:
            user.ExpiryDate = new_expiry
            db.session.commit()
            flash('Plan updated Successfully', 'info')
        else:
            flash('Credentials doesnt match', 'info')
    else:
        flash('Id doesnt match', 'info')
        
    return redirect(url_for('MyDetails'))

@app.route('/ViewStylish/', methods=['GET', 'POST'])
def ViewStylish():
    if request.method == 'POST':
        return redirect(url_for('ViewStylish'))
    sty = StylishDetails.query.all()
    return render_template('ViewStylish.html', sty=sty)

@app.route('/User_CP/', methods=['GET', 'POST'])
def User_CP():
    if request.method == 'POST':
        CurrentPassword = request.form['CurrentPassword']
        NewPassword = request.form['NewPassword']
        ConfirmPassword = request.form['ConfirmPassword']
        
        uid = session.get('Stylish_id')
        user = StylishDetails.query.get(uid)
        if user and user.Password == CurrentPassword:
            if NewPassword == ConfirmPassword:
                user.Password = NewPassword
                db.session.commit()
                flash('Passwords Changed Successfully', 'info')
            else:
                flash('New Passwords doesnt match', 'info')
        else:
            flash('Current Password doesnt match', 'info')
        return render_template('User_CP.html')
    return render_template('User_CP.html')

@app.route('/ChangePassword/', methods=['GET', 'POST'])
def ChangePassword():
    if request.method == 'POST':
        CurrentPassword = request.form['CurrentPassword']
        NewPassword = request.form['NewPassword']
        ConfirmPassword = request.form['ConfirmPassword']
        
        uid = session.get('Stylish_id')
        user = StylishDetails.query.get(uid)
        if user and user.Password == CurrentPassword:
            if NewPassword == ConfirmPassword:
                user.Password = NewPassword
                db.session.commit()
                flash('Passwords Changed Successfully', 'info')
            else:
                flash('New Passwords doesnt match', 'info')
        else:
            flash('Current Password doesnt match', 'info')
        return render_template('ChangePassword.html')
    return render_template('ChangePassword.html')

@app.route('/AcceptStylish/', methods=['GET', 'POST'])
def AcceptStylish():
    if request.method == 'POST':
        return redirect(url_for('AcceptStylish'))
    sty = StylishDetails.query.filter_by(Status='Pending').all()
    return render_template('AcceptStylish.html', sty=sty)

@app.route('/ManageSubscription/', methods=['GET', 'POST'])
def ManageSubscription():
    if request.method == 'POST':
        return redirect(url_for('ManageSubscription'))
    sub = Subscription.query.get(1)
    half = sub.halfyear if sub else 0
    year = sub.year if sub else 0
    return render_template('ManageSubscription.html', half=half, year=year)

@app.route('/AcceptRequest/<int:id>/')
def AcceptRequest(id):
    sty = StylishDetails.query.get(id)
    if sty:
        sty.Status = 'Confirmed'
        db.session.commit()
        flash('Requested Accepted', 'info')
    return redirect(url_for('AcceptStylish'))

@app.route('/UpdateSubs/', methods=['POST'])
def UpdateSubs():
    half = request.form['half']
    year = request.form['year']
    sub = Subscription.query.get(1)
    if sub:
        sub.halfyear = int(half)
        sub.year = int(year)
        db.session.commit()
        flash('Pricing Changed', 'info')
    return redirect(url_for('ManageSubscription'))

@app.route('/Chatreply/', methods=['POST'])
def Chatreply():
    MType = request.form.get('MessageType')
    currdate = datetime.datetime.now()
    
    Uid = session.get('User_id')
    Sid = request.form.get('Sid')
    
    if MType == "Text":
        inputtext = request.form.get('text')
        new_chat = ChatDetails(
            Type=MType,
            MsgFrom="User",
            Context=inputtext,
            ContextImage='',
            Uid=Uid,
            Sid=Sid,
            Datetime=currdate
        )
    else:
        inputtext = request.form.get('image')
        new_chat = ChatDetails(
            Type=MType,
            MsgFrom="User",
            Context='',
            ContextImage=inputtext,
            Uid=Uid,
            Sid=Sid,
            Datetime=currdate
        )
    db.session.add(new_chat)
    db.session.commit()
    
    return jsonify({'respond': 'Success'})

@app.route('/StylishChatreply/', methods=['POST'])
def StylishChatreply():
    MType = request.form.get('MessageType')
    currdate = datetime.datetime.now()
    
    Uid = request.form.get('Uid')
    Sid = session.get('Stylish_id')
    
    if MType == "Text":
        inputtext = request.form.get('text')
        new_chat = ChatDetails(
            Type=MType,
            MsgFrom="Stylish",
            Context=inputtext,
            ContextImage='',
            Uid=Uid,
            Sid=Sid,
            Datetime=currdate
        )
    else:
        inputtext = request.form.get('image')
        new_chat = ChatDetails(
            Type=MType,
            MsgFrom="Stylish",
            Context='',
            ContextImage=inputtext,
            Uid=Uid,
            Sid=Sid,
            Datetime=currdate
        )
    db.session.add(new_chat)
    db.session.commit()
    
    return jsonify({'respond': 'Success'})

@app.route('/FillUserChat/', methods=['POST'])
def FillUserChat():
    Sid = request.form.get('Sid')
    UserId = session.get('User_id')
    
    chats = ChatDetails.query.filter_by(Uid=UserId, Sid=Sid).order_by(ChatDetails.Datetime).all()
    
    answer = ""
    for x in chats:
        chattype = x.Type
        if chattype == "Text":
            chatcontent = x.Context
        else:
            chatcontent = x.ContextImage
        chatmessagefrom = x.MsgFrom
        chatdatetime = x.Datetime.strftime('%Y-%m-%d %H:%M:%S')
        
        answer += chattype + "&" + str(chatcontent) + "&" + chatmessagefrom + "&" + str(chatdatetime) + "#"
        
    return jsonify({'respond': answer})

@app.route('/FillStylishChat/', methods=['POST'])
def FillStylishChat():
    UserId = request.form.get('Uid')
    Sid = session.get('Stylish_id')
    
    chats = ChatDetails.query.filter_by(Uid=UserId, Sid=Sid).order_by(ChatDetails.Datetime).all()
    
    answer = ""
    for x in chats:
        chattype = x.Type
        if chattype == "Text":
            chatcontent = x.Context
        else:
            chatcontent = x.ContextImage
        chatmessagefrom = x.MsgFrom
        chatdatetime = x.Datetime.strftime('%Y-%m-%d %H:%M:%S')
        
        answer += chattype + "&" + str(chatcontent) + "&" + chatmessagefrom + "&" + str(chatdatetime) + "#"
        
    return jsonify({'respond': answer})

if __name__ == '__main__':
    app.run(port=8000, debug=True)
