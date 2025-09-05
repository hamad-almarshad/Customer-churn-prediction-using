# 1) استيراد المكتبات
import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, f1_score, roc_auc_score

print("✅ المكتبات جاهزة")



```python
# 2) عرض الملفات للتأكد من الأسماء
print(os.listdir())

```

    ['.anaconda', '.conda', '.condarc', '.continuum', '.idlerc', '.ipynb_checkpoints', '.ipython', '.jupyter', '.keras', '.matplotlib', '.spyder-py3', 'Amiri,Cairo.zip', 'Amiri-Regular.ttf', 'Amiri-Regular.ttf.py', 'anaconda3', 'anaconda_projects', 'AppData', 'Application Data', 'Churn_Modelling.csv', 'Contacts', 'Cookies', 'customer_behavior_project', 'Desktop', 'Documents', 'Downloads', 'Favorites', 'Links', 'Local Settings', 'Microsoft', 'Music', 'My Documents', 'NetHood', 'NTUSER.DAT', 'ntuser.dat.LOG1', 'ntuser.dat.LOG2', 'NTUSER.DAT{ef73d81f-fed0-11ef-90be-f697264bd942}.TM.blf', 'NTUSER.DAT{ef73d81f-fed0-11ef-90be-f697264bd942}.TMContainer00000000000000000001.regtrans-ms', 'NTUSER.DAT{ef73d81f-fed0-11ef-90be-f697264bd942}.TMContainer00000000000000000002.regtrans-ms', 'ntuser.ini', 'OneDrive', 'PCManger', 'Pictures', 'PrintHood', 'Recent', 'sample_submission.csv', 'Saved Games', 'Searches', 'SendTo', 'Start Menu', 'Templates', 'test.csv', 'train.csv', 'Untitled.ipynb', 'untitled.py', 'untitled.txt', 'Untitled1.ipynb', 'untitled1.txt', 'Untitled10.ipynb', 'Untitled11.ipynb', 'Untitled12.ipynb', 'Untitled13.ipynb', 'Untitled14.ipynb', 'Untitled15.ipynb', 'Untitled16.ipynb', 'Untitled17.ipynb', 'Untitled18.ipynb', 'Untitled19.ipynb', 'Untitled2.ipynb', 'Untitled20.ipynb', 'Untitled21.ipynb', 'Untitled22.ipynb', 'Untitled23.ipynb', 'Untitled24.ipynb', 'Untitled25.ipynb', 'Untitled26.ipynb', 'Untitled3.ipynb', 'Untitled4.ipynb', 'Untitled5.ipynb', 'Untitled6.ipynb', 'Untitled7.ipynb', 'Untitled8.ipynb', 'Untitled9.ipynb', 'Videos']
    


```python
# 3) قراءة الملفات ودمجها
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")
churn = pd.read_csv("Churn_Modelling.csv")

df = pd.concat([train, test, churn], ignore_index=True)
print("حجم البيانات بعد الدمج:", df.shape)
df.head()

```

    حجم البيانات بعد الدمج: (1010000, 28)
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>id</th>
      <th>age</th>
      <th>job</th>
      <th>marital</th>
      <th>education</th>
      <th>default</th>
      <th>balance</th>
      <th>housing</th>
      <th>loan</th>
      <th>contact</th>
      <th>...</th>
      <th>customer_id</th>
      <th>credit_score</th>
      <th>country</th>
      <th>gender</th>
      <th>tenure</th>
      <th>products_number</th>
      <th>credit_card</th>
      <th>active_member</th>
      <th>estimated_salary</th>
      <th>churn</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0.0</td>
      <td>42</td>
      <td>technician</td>
      <td>married</td>
      <td>secondary</td>
      <td>no</td>
      <td>7.0</td>
      <td>no</td>
      <td>no</td>
      <td>cellular</td>
      <td>...</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1.0</td>
      <td>38</td>
      <td>blue-collar</td>
      <td>married</td>
      <td>secondary</td>
      <td>no</td>
      <td>514.0</td>
      <td>no</td>
      <td>no</td>
      <td>unknown</td>
      <td>...</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2.0</td>
      <td>36</td>
      <td>blue-collar</td>
      <td>married</td>
      <td>secondary</td>
      <td>no</td>
      <td>602.0</td>
      <td>yes</td>
      <td>no</td>
      <td>unknown</td>
      <td>...</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3.0</td>
      <td>27</td>
      <td>student</td>
      <td>single</td>
      <td>secondary</td>
      <td>no</td>
      <td>34.0</td>
      <td>yes</td>
      <td>no</td>
      <td>unknown</td>
      <td>...</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4.0</td>
      <td>26</td>
      <td>technician</td>
      <td>married</td>
      <td>secondary</td>
      <td>no</td>
      <td>889.0</td>
      <td>yes</td>
      <td>no</td>
      <td>cellular</td>
      <td>...</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
      <td>NaN</td>
    </tr>
  </tbody>
</table>
<p>5 rows × 28 columns</p>
</div>




```python
# 4) تحديد الهدف وإزالة الأعمدة الغير مهمة
target = 'churn'
df = df.drop(columns=['id','customer_id'], errors='ignore')

# فصل المتغيرات
X = df.drop(columns=[target])
y = df[target]

print("X:", X.shape)
print("y:", y.shape)

```

    X: (1010000, 25)
    y: (1010000,)
    


```python
# 5) تقسيم البيانات إلى Train/Test

# التأكد من عدم وجود قيم مفقودة في الهدف
print("عدد القيم المفقودة في الهدف:", y.isnull().sum())

# إزالة أي صفوف فيها قيم مفقودة في الهدف
X = X[y.notnull()]
y = y[y.notnull()]

from sklearn.model_selection import train_test_split

# التقسيم الصحيح
X_train, X_test, y_train, y_test = train_test_split(
    X,               # المتغيرات المستقلة
    y,               # المتغير الهدف
    test_size=0.2,   # 20% بيانات اختبار
    random_state=42, # لتكرار نفس النتيجة
    stratify=y       # للحفاظ على توزيع الهدف
)

print("حجم بيانات التدريب:", X_train.shape)
print("حجم بيانات الاختبار:", X_test.shape)

```

    عدد القيم المفقودة في الهدف: 0
    حجم بيانات التدريب: (8000, 25)
    حجم بيانات الاختبار: (2000, 25)
    


```python
# 6) تجهيز Preprocessor
numeric_features = X_train.select_dtypes(include=['int64','float64']).columns
categorical_features = X_train.select_dtypes(exclude=['int64','float64']).columns

numeric_transformer = Pipeline(steps=[('imputer', SimpleImputer(strategy='median'))])
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

```


```python
# 7) تدريب Random Forest
rf_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('model', RandomForestClassifier(n_estimators=200, random_state=42, class_weight='balanced'))
])

rf_pipeline.fit(X_train, y_train)

y_pred = rf_pipeline.predict(X_test)

# تقييم النموذج
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1 Score:", f1_score(y_test, y_pred, average='macro'))
print(classification_report(y_test, y_pred))

```

    C:\Users\hmad_\anaconda3\envs\customer\lib\site-packages\sklearn\impute\_base.py:635: UserWarning: Skipping features without any observed values: ['day' 'duration' 'campaign' 'pdays' 'previous' 'y']. At least one non-missing value is needed for imputation with strategy='median'.
      warnings.warn(
    C:\Users\hmad_\anaconda3\envs\customer\lib\site-packages\sklearn\impute\_base.py:635: UserWarning: Skipping features without any observed values: ['job' 'marital' 'education' 'default' 'housing' 'loan' 'contact' 'month'
     'poutcome']. At least one non-missing value is needed for imputation with strategy='most_frequent'.
      warnings.warn(
    

    Accuracy: 0.8605
    F1 Score: 0.7408410775252088
                  precision    recall  f1-score   support
    
             0.0       0.87      0.97      0.92      1593
             1.0       0.77      0.44      0.56       407
    
        accuracy                           0.86      2000
       macro avg       0.82      0.71      0.74      2000
    weighted avg       0.85      0.86      0.85      2000
    
    

    C:\Users\hmad_\anaconda3\envs\customer\lib\site-packages\sklearn\impute\_base.py:635: UserWarning: Skipping features without any observed values: ['day' 'duration' 'campaign' 'pdays' 'previous' 'y']. At least one non-missing value is needed for imputation with strategy='median'.
      warnings.warn(
    C:\Users\hmad_\anaconda3\envs\customer\lib\site-packages\sklearn\impute\_base.py:635: UserWarning: Skipping features without any observed values: ['job' 'marital' 'education' 'default' 'housing' 'loan' 'contact' 'month'
     'poutcome']. At least one non-missing value is needed for imputation with strategy='most_frequent'.
      warnings.warn(
    


```python
# 8) Feature Importance صحيحة بدون أي ValueError أو AttributeError

importances = rf_pipeline.named_steps['model'].feature_importances_

# الحصول على أسماء الأعمدة بعد Preprocessing
all_features = rf_pipeline.named_steps['preprocessor'].get_feature_names_out()

# رسم Feature Importance
plt.figure(figsize=(12,10))
sns.barplot(x=importances, y=all_features)
plt.title("Feature Importance - Random Forest")
plt.show()

```


    
![png](output_7_0.png)
    



```python
# 9) بعض التصورات الأساسية

# توزيع churn
sns.countplot(x='churn', data=df)
plt.title("Distribution of Churn")
plt.show()

# العمر مقابل churn
sns.histplot(data=df, x='age', hue='churn', bins=30, kde=True)
plt.title("Age distribution by Churn")
plt.show()

# عدد المنتجات مقابل churn
sns.countplot(x='products_number', hue='churn', data=df)
plt.title("Number of Products vs Churn")
plt.show()

# ميزانية العميل مقابل churn
sns.boxplot(x='churn', y='balance', data=df)
plt.title("Balance vs Churn")
plt.show()

```


    
![png](output_8_0.png)
    



    
![png](output_8_1.png)
    



    
![png](output_8_2.png)
    



    
![png](output_8_3.png)
    



```python
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay, roc_curve, auc
# بديت اقيم النموذج وبما ان فيه مدرب ونحسب Accuracy
# التنبؤ على مجموعة الاختبار
y_pred = rf_pipeline.predict(X_test)
y_prob = rf_pipeline.predict_proba(X_test)[:,1]  # لاحظ استخدام [:,1] لاحتمال churn = 1

# دقة النموذج
acc = accuracy_score(y_test, y_pred)
print("Accuracy:", acc)

# تقرير التصنيف
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# مصفوفة الارتباك
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=rf_pipeline.classes_)
disp.plot(cmap='Blues')
plt.show()

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8,6))
plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
plt.plot([0,1],[0,1],'k--')  # خط عشوائي
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Random Forest")
plt.legend(loc="lower right")
plt.show()

```

    C:\Users\hmad_\anaconda3\envs\customer\lib\site-packages\sklearn\impute\_base.py:635: UserWarning: Skipping features without any observed values: ['day' 'duration' 'campaign' 'pdays' 'previous' 'y']. At least one non-missing value is needed for imputation with strategy='median'.
      warnings.warn(
    C:\Users\hmad_\anaconda3\envs\customer\lib\site-packages\sklearn\impute\_base.py:635: UserWarning: Skipping features without any observed values: ['job' 'marital' 'education' 'default' 'housing' 'loan' 'contact' 'month'
     'poutcome']. At least one non-missing value is needed for imputation with strategy='most_frequent'.
      warnings.warn(
    C:\Users\hmad_\anaconda3\envs\customer\lib\site-packages\sklearn\impute\_base.py:635: UserWarning: Skipping features without any observed values: ['day' 'duration' 'campaign' 'pdays' 'previous' 'y']. At least one non-missing value is needed for imputation with strategy='median'.
      warnings.warn(
    C:\Users\hmad_\anaconda3\envs\customer\lib\site-packages\sklearn\impute\_base.py:635: UserWarning: Skipping features without any observed values: ['job' 'marital' 'education' 'default' 'housing' 'loan' 'contact' 'month'
     'poutcome']. At least one non-missing value is needed for imputation with strategy='most_frequent'.
      warnings.warn(
    

    Accuracy: 0.8605
    
    Classification Report:
                   precision    recall  f1-score   support
    
             0.0       0.87      0.97      0.92      1593
             1.0       0.77      0.44      0.56       407
    
        accuracy                           0.86      2000
       macro avg       0.82      0.71      0.74      2000
    weighted avg       0.85      0.86      0.85      2000
    
    


    
![png](output_9_2.png)
    



    
![png](output_9_3.png)
    



```python
# توزيع churn
# بديت اعطيه التصورات اضافية جاهزه EDA
plt.figure(figsize=(6,4))
sns.countplot(x='churn', data=df)
plt.title("Distribution of Churn")
plt.show()

# العمر مقابل churn
plt.figure(figsize=(8,6))
sns.histplot(data=df, x='age', hue='churn', bins=30, kde=True)
plt.title("Age distribution by Churn")
plt.show()

# عدد المنتجات مقابل churn
plt.figure(figsize=(8,6))
sns.countplot(x='products_number', hue='churn', data=df)
plt.title("Number of Products vs Churn")
plt.show()

# الراتب المقدر مقابل churn
plt.figure(figsize=(8,6))
sns.boxplot(x='churn', y='estimated_salary', data=df)
plt.title("Estimated Salary vs Churn")
plt.show()

```


    
![png](output_10_0.png)
    



    
![png](output_10_1.png)
    



    
![png](output_10_2.png)
    



    
![png](output_10_3.png)
    



```python

```
