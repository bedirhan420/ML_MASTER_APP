#region IMPORTS
import sys
import tkinter as tk
from tkinter import filedialog, messagebox,ttk,Menu
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from sklearn.preprocessing import LabelEncoder,StandardScaler,label_binarize
from sklearn.linear_model import LinearRegression,LogisticRegression,Lasso,LassoCV,Ridge,RidgeCV,ElasticNet,ElasticNetCV
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC,SVR
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier,DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier,RandomForestRegressor,GradientBoostingClassifier
from sklearn.cluster import AgglomerativeClustering,KMeans,DBSCAN
from catboost import CatBoostClassifier
import scipy.stats as stats
import scipy.cluster.hierarchy as sch
from sklearn.model_selection import train_test_split,cross_val_score, KFold, StratifiedKFold,GridSearchCV,RandomizedSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score, accuracy_score, f1_score, precision_score, recall_score,confusion_matrix,roc_curve, roc_auc_score, precision_recall_curve, auc
from sklearn.pipeline import make_pipeline
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import operator
import sys
import io
import numpy as np
from collections import Counter
import joblib
from scipy.special import softmax
from sklearn.metrics import pairwise_distances_argmin_min
from tabpfn import TabPFNClassifier,TabPFNRegressor

#endregion

class MLMasterApp:

    #region CONSTRUCTION
    def __init__(self, root):
        self.root = root
        self.root.title("ML MASTER")
        if sys.platform == "darwin":
            self.root.geometry("1300x700")
        else:
            self.root.geometry("1000x600")
        self.canvas = None
        self.selected_page = tk.StringVar(value="Data Preprocessing")
        self.file_loaded = False  

        self.create_widgets()
        self.hide_preprocessing_widgets()
        self.update_navigation_buttons()

        self.root.columnconfigure(0, weight=1)
        self.root.columnconfigure(1, weight=1)
        self.root.rowconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)
        self.root.rowconfigure(2, weight=1)
        self.root.rowconfigure(3, weight=1)
        self.root.rowconfigure(4, weight=1)
        self.root.rowconfigure(5, weight=5)
        self.define_hyperparameter_map()
    #endregion

    #region GUI
    def create_widgets(self):
        self.title_label = tk.Label(self.root, text="ML MASTER", font=("Arial", 16))
        self.title_label.grid(row=0, column=0, padx=10, pady=10, sticky='nw')

        self.right_buttons_frame = tk.Frame(self.root)
        self.right_buttons_frame.grid(row=0, column=1, padx=10, pady=10, sticky='ne')

        self.data_preprocessing_button = tk.Button(self.right_buttons_frame, text="Data Preprocessing", command=self.go_to_data_preprocessing, cursor="hand2")
        self.data_preprocessing_button.grid(row=0, column=0, padx=5, pady=10, sticky='ne')
        
        self.feature_engineering_button = tk.Button(self.right_buttons_frame, text="Feature Engineering", command=self.go_to_feature_engineering, cursor="hand2")
        self.feature_engineering_button.grid(row=0, column=1, padx=5, pady=10, sticky='ne')

        self.hypotesis_tests_button = tk.Button(self.right_buttons_frame,text="Hypotesis Tests",command=self.go_to_hypotesis_tests,cursor="hand2")
        self.hypotesis_tests_button.grid(row=0,column=2, padx=5, pady=10, sticky='ne')

        self.data_viz_button = tk.Button(self.right_buttons_frame, text="Data Visualization", command=self.go_to_data_viz, cursor="hand2")
        self.data_viz_button.grid(row=0, column=3, padx=5, pady=10, sticky='ne')

        self.model_training_button = tk.Button(self.right_buttons_frame, text="Model Training", command=self.go_to_model_training, cursor="hand2")
        self.model_training_button.grid(row=0, column=4, padx=5, pady=10, sticky='ne')

        self.load_file_button = tk.Button(self.root, text="Dosya Yükle", command=self.load_file, cursor="hand2")
        self.load_file_button.grid(row=1, column=0, padx=10, pady=5, sticky='w')

        self.analysis_frame = tk.Frame(self.root)

        self.analysis_options = ["İlk 5 Satır","Tüm Satırlar","Columnlar","Column İsimlerini Standardize Et", "Shape","Info", "Veri Tipleri", "Null Değerler","Null Değer Bilgileri","Unique","N-Unique","Korelasyon Matrisi","İstatistiksel Bilgiler","Tüm Aykırı Verileri Ayıkla"]
        self.analysis_var = tk.StringVar(value=self.analysis_options[0])
        self.analysis_menu = ttk.Combobox(self.analysis_frame, textvariable=self.analysis_var, values=self.analysis_options, cursor="hand2")
        self.analysis_menu.pack(side='left')

        self.analysis_button = tk.Button(self.analysis_frame, text="Göster", command=self.analyze_data, cursor="hand2")
        self.analysis_button.pack(side='left', padx=5)

        self.fill_na_button = tk.Button(self.root, text="Boş Verileri Doldur", command=self.fill_na, cursor="hand2")
        self.save_dataset_button = tk.Button(self.root, text="Güncel Veriyi Kaydet", command=self.save_dataset, cursor="hand2")


        self.query_input_grid = tk.Frame(self.root)
        self.query_input_grid.grid(row=4, column=0, columnspan=2, padx=10, pady=5, sticky='w')

        tk.Label(self.query_input_grid, text="Sıralama:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
        tk.Label(self.query_input_grid, text="Gruplama:").grid(row=1, column=0, padx=5, pady=5, sticky='w')
        tk.Label(self.query_input_grid, text="Filtreleme:").grid(row=2, column=0, padx=5, pady=5, sticky='w')
        tk.Label(self.query_input_grid,text="Filtre Değeri:").grid(row=3,column=0,padx=5,pady=5,sticky="w")
        tk.Label(self.query_input_grid,text="Filtre Koşulu:").grid(row=4,column=0,padx=5,pady=5,sticky="w")

        self.sort_combobox = ttk.Combobox(self.query_input_grid, values=[], state="readonly")
        self.sort_combobox.grid(row=0, column=1, padx=5, pady=5, sticky='w')

        self.group_combobox = ttk.Combobox(self.query_input_grid, values=[], state="readonly")
        self.group_combobox.grid(row=1, column=1, padx=5, pady=5, sticky='w')

        self.filter_combobox = ttk.Combobox(self.query_input_grid, values=[], state="readonly")
        self.filter_combobox.grid(row=2, column=1, padx=5, pady=5, sticky='w')

        self.filter_value_input = tk.Entry(self.query_input_grid)
        self.filter_value_input.grid(row=3, column=1, padx=5, pady=5, sticky='w')
         
        self.filter_condition_combobox = ttk.Combobox(self.query_input_grid, values=["<",">","=","<=",">=","!="], state="readonly")
        self.filter_condition_combobox.grid(row=4, column=1, padx=5, pady=5, sticky='w')

        self.query_button = tk.Button(self.query_input_grid, text="Sorgula", command=self.execute_query, cursor="hand2")
        self.query_button.grid(row=0, column=2, rowspan=3, padx=10, pady=5, sticky='w')

        self.result_frame = tk.Frame(self.root)
        self.result_frame.grid(row=5, column=0, columnspan=2, padx=10, pady=10)
                   
        self.tree = ttk.Treeview(self.result_frame)
        self.tree.grid(row=0, column=0, sticky='nsew')

        self.vsb = ttk.Scrollbar(self.result_frame, orient="vertical", command=self.tree.yview)
        self.vsb.grid(row=0, column=1, sticky='ns')
        self.hsb = ttk.Scrollbar(self.result_frame, orient="horizontal", command=self.tree.xview)
        self.hsb.grid(row=1, column=0, sticky='ew')

        self.tree.configure(yscrollcommand=self.vsb.set, xscrollcommand=self.hsb.set)

        self.result_frame.grid_rowconfigure(0, weight=1)
        self.result_frame.grid_columnconfigure(0, weight=1)

        self.tree.bind("<Double-1>", self.on_double_click_unique)
        self.tree.bind("<BackSpace>", self.delete_selected_rows)
        self.tree.bind("<Delete>", self.delete_selected_rows)
    
    def show_preprocessing_widgets(self):
        self.analysis_frame.grid(row=3, column=0, padx=10, pady=10, sticky='w')
        self.fill_na_button.grid(row=4, column=0, padx=10, pady=5, sticky='w')
        self.save_dataset_button.grid(row=5, column=0, padx=10, pady=5, sticky='w')
        self.query_input_grid.grid(row=4, column=1, padx=10, pady=5, sticky='w')
        self.result_frame.grid(row=6, column=0, columnspan=2, padx=10, pady=10, sticky='nsew')

    def show_load_file_button(self):
        self.load_file_button.grid()

    def update_comboboxes(self):
        columns = list(self.data.columns)
        self.sort_combobox['values'] = columns
        self.group_combobox['values'] = columns
        self.filter_combobox['values'] = columns

    def hide_preprocessing_widgets(self):
        self.analysis_frame.grid_remove()
        self.fill_na_button.grid_remove()
        self.save_dataset_button.grid_remove()
        self.result_frame.grid_remove()
        self.query_input_grid.grid_remove()

    def hide_load_file_button(self):
        self.load_file_button.grid_remove()
    
    def hide_plot_details(self):
        if hasattr(self, 'plot_details_frame'):
            self.plot_details_frame.grid_remove()
     
    def hide_feature_engineering(self):
        if hasattr(self,"feature_engineering_frame"):
            self.feature_engineering_frame.grid_remove()

    def hide_model_details(self):
        if hasattr(self, 'model_details_frame'):
            self.container.grid_remove()

    def hide_hypotesis_tests(self):
        if hasattr(self,"hypotesis_tests_frame"):
            self.hypotesis_tests_frame.grid_remove()
    
    def show_load_warning(self):
        messagebox.showinfo("Dosya Yükle", "Henüz bir dosya yüklemediniz. Lütfen Data Preprocessing sayfasından dosya yükleyiniz.")

    def go_to_data_preprocessing(self):
        self.selected_page.set("Data Preprocessing")
        self.update_navigation_buttons()
        self.show_load_file_button()
        if self.file_loaded:
            self.show_preprocessing_widgets()
        else:
            self.hide_preprocessing_widgets()
        self.hide_plot_details()
        self.hide_model_details()
        self.hide_feature_engineering()
        self.hide_hypotesis_tests()
        if self.canvas:
            self.canvas.get_tk_widget().grid_remove()
    
    def go_to_feature_engineering(self):
        self.selected_page.set("Feature Engineering")
        self.update_navigation_buttons()
        self.hide_preprocessing_widgets()
        self.hide_load_file_button()
        self.hide_plot_details()
        self.hide_model_details()
        self.hide_hypotesis_tests()
        if self.canvas: 
            self.canvas.get_tk_widget().grid_remove()
        self.hide_plot_details()
        if self.file_loaded:
            self.feature_engineering_page() 
        else:
            self.show_load_warning()
    
    def go_to_hypotesis_tests(self):
        self.selected_page.set("Hypotesis Tests")
        self.update_navigation_buttons()
        self.hide_preprocessing_widgets()
        self.hide_load_file_button()
        self.hide_plot_details()
        self.hide_model_details()
        self.hide_feature_engineering()
        if self.canvas: 
            self.canvas.get_tk_widget().grid_remove()
        self.hide_plot_details()
        if self.file_loaded:
            self.hypotesis_tests_page() 
        else:
            self.show_load_warning()

    def go_to_model_training(self):
        self.selected_page.set("Model Training")
        self.update_navigation_buttons()
        self.hide_preprocessing_widgets()
        self.hide_load_file_button()
        self.hide_model_details()
        self.hide_feature_engineering()
        self.hide_hypotesis_tests()
        if self.canvas: 
            self.canvas.get_tk_widget().grid_remove()
        self.hide_plot_details()
        if self.file_loaded:
            self.ask_model_details() 
        else:
           self.show_load_warning()

    def go_to_data_viz(self):
        self.selected_page.set("Data Visualization")
        self.update_navigation_buttons()
        self.hide_preprocessing_widgets()
        self.hide_model_details()
        self.hide_load_file_button()
        self.hide_feature_engineering()
        self.hide_hypotesis_tests()
        if self.file_loaded:
            self.ask_plot_details()
            if self.canvas:
                self.canvas.get_tk_widget().grid(row=2, column=1, padx=10, pady=10)
        else:
            self.show_load_warning()

    def update_navigation_buttons(self):
        self.data_preprocessing_button.config(relief=tk.SUNKEN if self.selected_page.get() == "Data Preprocessing" else tk.RAISED)
        self.data_viz_button.config(relief=tk.SUNKEN if self.selected_page.get() == "Data Visualization" else tk.RAISED)
        self.model_training_button.config(relief=tk.SUNKEN if self.selected_page.get() == "Model Training" else tk.RAISED)
        self.feature_engineering_button.config(relief=tk.SUNKEN if self.selected_page.get() == "Feature Engineering" else tk.RAISED)
        self.hypotesis_tests_button.config(relief=tk.SUNKEN if self.selected_page.get()=="Hypotesis Tests" else tk.RAISED)

    def clear_tree(self):
        self.tree.delete(*self.tree.get_children())
    #endregion

    #region DATA PREPROCESSING 
    def load_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv"), ("JSON files", "*.json"), ("Excel files", "*.xlsx")])
        if file_path:
            if file_path.endswith('.csv'):
                self.data = pd.read_csv(file_path)
                messagebox.showinfo("Başarılı", "CSV dosyası yüklendi.")
                self.show_raw_data()
                self.update_comboboxes()
            elif file_path.endswith('.json'):
                self.data = pd.read_json(file_path)
                messagebox.showinfo("Başarılı", "JSON dosyası yüklendi.")
                self.show_raw_data()
                self.update_comboboxes()
            elif file_path.endswith('.xlsx'):
                self.data = pd.read_excel(file_path)
                messagebox.showinfo("Başarılı", "XLSX dosyası yüklendi.")
                self.show_raw_data()
                self.update_comboboxes()
            else:
                messagebox.showerror("Hata", "Desteklenmeyen dosya formatı.")
                return
            self.file_loaded = True
            self.show_preprocessing_widgets()
    
    def analyze_data(self):
        self.clear_tree()
        option = self.analysis_var.get()
        if option == "İlk 5 Satır":
            self.show_raw_data()
        elif option == "Tüm Satırlar":
            self.show_raw_data(is_head=False)
        elif option == "Columnlar":
            self.show_columns()
        elif option == "Column İsimlerini Standardize Et":
            self.standartized_column_names()
        elif option == "Shape":
            self.show_in_text_widget(str(self.data.shape))
        elif option == "Veri Tipleri":
            self.show_data_types()
        elif option == "Null Değerler":
            self.show_null_values()
        elif option == "Null Değer Bilgileri":
            self.show_null_values_infos()
        elif option == "Korelasyon Matrisi":
            self.show_corr_matrix()
        elif option == "İstatistiksel Bilgiler":
            self.show_statistical_infos()
        elif option == "Info":
            self.show_dataset_info()
        elif option == "Tüm Aykırı Verileri Ayıkla":
            self.remove_outliers_for_all_columns()
        elif option == "Unique":
            self.show_unique()
        elif option == "N-Unique":
            self.show_unique_number()
    
    def show_raw_data(self,is_head=True):
        self.clear_tree()
        self.tree["column"] = list(self.data.columns)
        self.tree["show"] = "headings"

        for col in self.tree["columns"]:
            self.tree.heading(col, text=col)

        if is_head:
            for index, row in self.data.head().iterrows():
                self.tree.insert("", "end",iid=index, values=list(row))
        else:
            for index, row in self.data.iterrows():
                self.tree.insert("", "end",iid=index ,values=list(row))

    def fill_na(self):
        def fill_method():
            choice = fill_choice.get()
            if choice == "Ortalama":
                for column in self.data.select_dtypes(include=["number"]).columns:
                    self.data[column].fillna(self.data[column].mean(), inplace=True)
            elif choice == "Medyan":
                for column in self.data.select_dtypes(include=["number"]).columns:
                    self.data[column].fillna(self.data[column].median(), inplace=True)
            for column in self.data.select_dtypes(include=["object"]).columns:
                self.data[column].fillna(self.data[column].mode()[0], inplace=True)
            messagebox.showinfo("Başarılı", "Boş veriler dolduruldu.")
            self.show_null_values()
            fill_window.destroy()

        fill_window = tk.Toplevel(self.root)
        fill_window.title("Boş Verileri Doldur")
        fill_window.geometry("300x100")

        tk.Label(fill_window, text="Numerik veriler için doldurma yöntemi:").pack(pady=5)
        fill_choice = tk.StringVar(value="Ortalama")
        tk.Radiobutton(fill_window, text="Ortalama", variable=fill_choice, value="Ortalama").pack(anchor='w')
        tk.Radiobutton(fill_window, text="Medyan", variable=fill_choice, value="Medyan").pack(anchor='w')

        tk.Button(fill_window, text="Doldur", command=fill_method, cursor="hand2").pack(pady=5)
    
    def get_outlier_indices(self, column_name):
        if column_name not in self.data.select_dtypes(include=[np.number]).columns:
            print(f"Uyarı: '{column_name}' sütunu sayısal değil.")
            return []
        Q1 = np.percentile(self.data[column_name], 25)
        Q3 = np.percentile(self.data[column_name], 75)
        IQR = Q3 - Q1
        outlier_step = IQR * 1.5
        outlier_indices = self.data[(self.data[column_name] < Q1 - outlier_step) | (self.data[column_name] > Q3 + outlier_step)].index
        return outlier_indices.tolist()
    
    def remove_outliers_for_all_columns(self):
        all_indices_to_drop = []
        for feature in self.data.select_dtypes(include=[np.number]).columns:
            all_indices_to_drop.extend(self.get_outlier_indices(feature))
        
        unique_indices_to_drop = list(set(all_indices_to_drop))
        if not unique_indices_to_drop:
            messagebox.showinfo("Bilgi", "Silinecek aykırı değer bulunamadı.")
            return
        
        rows_deleted = len(unique_indices_to_drop)
        self.data = self.data.drop(unique_indices_to_drop, axis=0).reset_index(drop=True)
        messagebox.showinfo("Başarılı", f"Toplam {rows_deleted} adet aykırı satır silindi!")
        self.show_raw_data()
    
    def show_in_text_widget(self, text):
        self.clear_tree()
        self.tree["column"] = ["Info"]
        self.tree["show"] = "headings"
        self.tree.heading("Info", text="Info")
        self.tree.insert("", "end", values=[text])

    def standartized_column_names(self):
        if self.data is None:
            messagebox.showwarning("Uyarı", "Lütfen önce bir veri seti yükleyin.")
            return

        # 2. List comprehension ile tüm sütunları tek seferde dönüştür
        new_column_names = [col.strip().replace(' ', '_').lower() for col in self.data.columns]
        
        # 3. DataFrame'in sütun isimlerini yeni oluşturulan liste ile güncelle
        self.data.columns = new_column_names
        
        # 4. Kullanıcıya işlemin tamamlandığını bildir
        messagebox.showinfo("Başarılı", "Sütun isimleri başarıyla standartlaştırıldı.")
        
        # 5. Arayüzdeki sütun listesini yenilemek için show_columns fonksiyonunu çağır
        self.show_columns()

    def show_columns(self): 
        option = self.analysis_var.get()
        self.clear_tree()
        self.tree["column"] = ["Columns"]
        self.tree["show"] = "headings"
        self.tree.heading("Columns", text="Columns")
        for col in self.data.columns:
            self.tree.insert("", "end", values=[col])
        
        if option ==  "Columnlar":
            if sys.platform == "darwin":  # macOS ise
                self.tree.bind("<Button-2>", self.show_context_menu)
            else:  # Windows/Linux
                self.tree.bind("<Button-3>", self.show_context_menu)
    
    def show_context_menu(self, event):
        self.context_menu = Menu(self.root, tearoff=0)
        self.context_menu.add_command(label="Delete", command=lambda: self.delete_column(event))
        self.context_menu.add_command(label="Rename",command=lambda:self.rename_column(event))
        self.context_menu.add_command(label="Split",command=lambda:self.split_column(event))
        self.context_menu.add_command(label="Replace",command=lambda:self.replace_value(event))
        self.context_menu.add_command(label="Convert Dtype",command=lambda:self.convertDType(event))
        self.context_menu.add_command(label="Remove Outliers",command=lambda:self.remove_outliers_from_one_column(event))
        self.context_menu.post(event.x_root, event.y_root)

    def delete_column(self, event):
        item = self.tree.identify_row(event.y)
        column_name = self.tree.item(item, "values")[0]
        self.data.drop(columns=[column_name], inplace=True)
        self.show_columns()
    
    def rename_column(self,event):
        try:
            item = self.tree.identify_row(event.y)
            if not item:
                return

            column_name = self.tree.item(item,"values")[0]
        except IndexError:
            return

        new_name = tk.simpledialog.askstring(
            "Yeni İsim",f"'{column_name}' için yeni isim giriniz:",parent=self.root
        )
        
        if not new_name:
            return
        
        try:
            self.data.rename(columns={column_name:new_name},inplace=True)
            messagebox.showinfo(
                    "Başarılı",
                    f"'{column_name}' sütununun ismi '{new_name}' olarak değiştirildi."
                )
            self.show_columns()
        except Exception as e:
            messagebox.showerror("Hata", f"Bir hata oluştu:\n{e}")
        
    def replace_value(self, event):
        try:
            item = self.tree.identify_row(event.y)
            if not item:  
                return
            column_name = self.tree.item(item, "values")[0]
        except IndexError:
            return
        from_value = tk.simpledialog.askstring(
            "Değer Değiştir",
            f"'{column_name}' sütununda değiştirilecek değer:",
            parent=self.root
        )

        if not from_value:
            return

        to_value = tk.simpledialog.askstring(
            "Değer Değiştir",
            f"'{from_value}' yerine yazılacak yeni değer:",
            parent=self.root
        )
        
        if to_value is None:
            return

        try:
            self.data[column_name] = self.data[column_name].astype(str).str.replace(from_value, to_value)

            messagebox.showinfo(
                "Başarılı",
                f"'{column_name}' sütunundaki '{from_value}' değerleri '{to_value}' ile değiştirildi."
            )
        except Exception as e:
            messagebox.showerror("Hata", f"Bir hata oluştu:\n{e}")
    
    def split_column(self,event):
        separator = tk.simpledialog.askstring("Input", "Enter the character to split by:", parent=self.root)
        if not separator:
            return
        item = self.tree.identify_row(event.y)
        column_name = self.tree.item(item, "values")[0]
        self.data[column_name] = self.data[column_name].apply(lambda x: self.handle_split(x, separator))
        self.show_columns()
        messagebox.showinfo("Başarılı", f"'{separator}'e göre ayrılma işlemi gerçekleştiridi")

    def handle_split(self, value, separator):
        value = str(value).split(separator)
        return value[0]  

    def convertDType(self,event):
        type = tk.simpledialog.askstring("Input", "Enter the type you want to convert:", parent=self.root)
        if not type:
            return
        item = self.tree.identify_row(event.y)
        column_name = self.tree.item(item, "values")[0]
        self.data[column_name] = self.data[column_name].apply(lambda x: self.handle_convert(x,type))
        self.show_data_types()
        messagebox.showinfo("Başarılı", f"Veri tipi {type} olarak kaydedildi")

    def remove_outliers_from_one_column(self, event):
        try:
            item = self.tree.identify_row(event.y)
            column_name = self.tree.item(item, "values")[0]
        except IndexError:
            print("Geçerli bir sütun seçilemedi.")
            return

        indices_to_drop = self.get_outlier_indices(column_name)
        
        if not indices_to_drop:
            messagebox.showinfo("Bilgi", f"'{column_name}' sütununda silinecek aykırı değer bulunamadı.")
            return

        rows_deleted = len(indices_to_drop)
        self.data = self.data.drop(indices_to_drop, axis=0).reset_index(drop=True)
        
        messagebox.showinfo("Başarılı", f"'{column_name}' sütununa göre {rows_deleted} adet aykırı satır silindi!")
        
        self.show_columns()
    
    def handle_convert(self, value, data_type):
        try:
            if data_type == "int":
                return int(value)
            elif data_type == "float":
                return float(value)
            elif data_type == "str":
                return str(value)
            elif data_type == "bool":
                return bool(value)
            else:
                raise ValueError(f"Unsupported data type: {data_type}")
        except ValueError as e:
            print(f"Error converting value {value} to {data_type}: {e}")
            return None  
    
    def show_data_types(self):
        self.clear_tree()
        self.tree["column"] = ["Column", "Pandas DataType", "Statistical Type"]
        self.tree["show"] = "headings"
        
        self.tree.heading("Column", text="Sütun Adı")
        self.tree.heading("Pandas DataType", text="Veri Tipi (Pandas)")
        self.tree.heading("Statistical Type", text="İstatistiksel Tip")

        self.tree.column("Column", width=150, anchor="w")
        self.tree.column("Pandas DataType", width=150, anchor="w")
        self.tree.column("Statistical Type", width=200, anchor="w")

        for col in self.data.columns:
            pandas_dtype = self.data[col].dtype
            statistical_dtype = self.get_statistical_type(self.data[col])
            
            self.tree.insert("", "end", values=[col, str(pandas_dtype), statistical_dtype])
    
    def get_statistical_type(self, series: pd.Series) -> str:
      
        dtype = series.dtype

        if pd.api.types.is_categorical_dtype(dtype) and series.cat.ordered:
            return "Sıralı Kategorik (Ordinal)"

        if pd.api.types.is_string_dtype(dtype) or pd.api.types.is_categorical_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            return "Nominal Kategorik (Nitel)"

        if pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
            return "Zaman Serisi (Tarih/Saat)"
        
        if pd.api.types.is_numeric_dtype(dtype):
            unique_count = series.nunique()
            
            if unique_count <= 25 and unique_count / len(series) < 0.1:
                return "Sıralı Kategorik (Ordinal)"
            
            if pd.api.types.is_float_dtype(dtype):
                return "Sürekli Sayısal (Nicel)"
            else: # Integer
                return "Ayrık Sayısal (Nicel)"
                
        return "Bilinmiyor"
    
    def show_dataset_info(self):
        self.clear_tree()
        self.tree["columns"] = ["Column", "Info"]
        self.tree["show"] = "headings"
        self.tree.heading("Column", text="Column")
        self.tree.heading("Info", text="Info")

        buffer = io.StringIO()
        sys.stdout = buffer
        self.data.info()
        sys.stdout = sys.__stdout__

        info_lines = buffer.getvalue().splitlines()
        
        for line in info_lines[1:]:
            col_info = line.split(maxsplit=1)
            if len(col_info) == 2:
                col, info = col_info
                self.tree.insert("", "end", values=[col.strip(), info.strip()])
            else:
                self.tree.insert("", "end", values=["", line.strip()])

    def show_null_values(self):
        self.clear_tree()
        
        null_data = self.data[self.data.isnull().any(axis=1)]
        
        if null_data.empty:
            self.tree["column"] = ["Status"]
            self.tree["show"] = "headings"
            self.tree.heading("Status", text="Status")
            self.tree.insert("", "end", values=["Null değer içeren satır bulunamadı."])
            return
            
        self.tree["column"] = list(null_data.columns)
        self.tree["show"] = "headings"
        
        for col in null_data.columns:
            self.tree.heading(col, text=col)
            
        for index, row in null_data.iterrows():
            display_values = [item if pd.notna(item) else "NULL" for item in row]
            self.tree.insert("", "end", iid=index, values=display_values)
      
    def delete_selected_rows(self,event):
        selected_items = self.tree.selection()
        
        if not selected_items:
            messagebox.showwarning("Uyarı", "Lütfen silmek için en az bir satır seçin.")
            return

        confirm = messagebox.askyesno("Onay", f"{len(selected_items)} adet satırı kalıcı olarak silmek istediğinizden emin misiniz?")
        
        if not confirm:
            return
            
        indices_to_drop = [int(item_id) for item_id in selected_items]
        
        if not indices_to_drop:
            messagebox.showwarning("Uyarı", "Satırlar bulunamadı !")
            return
  
        self.data.drop(indices_to_drop, inplace=True)
        
        messagebox.showinfo("Başarılı", f"{len(selected_items)} adet satır başarıyla silindi.")
        
        self.show_raw_data(is_head=False)    
        
    def show_null_values_infos(self):
        self.clear_tree()
        self.tree["column"] = ["Column", "Null Values","Percentage"]
        self.tree["show"] = "headings"
        self.tree.heading("Column", text="Column")
        self.tree.heading("Null Values", text="Null Values")
        self.tree.heading("Percentage",text="Percentage")
        for col, null_count in sorted(self.data.isnull().sum().items(),key=lambda x:x[1]):
            percentage = (null_count/len(self.data))*100
            self.tree.insert("", "end", values=[col, null_count,f"{percentage:.2f} %"])
    
    def show_statistical_infos(self):
        self.clear_tree()
        stats = self.data.describe().T
        self.tree["column"] = ["Columns"] + stats.columns.tolist()
        self.tree["show"] = "headings"

        self.tree.heading("Columns", text="Columns")
        for col in stats.columns:
            self.tree.heading(col, text=col)

        for stat, values in stats.iterrows():
            self.tree.insert("", "end", values=[stat] + values.tolist())
        
    def show_corr_matrix(self):
        """Calculates and displays the correlation matrix in the Treeview and as a plot."""
        if self.data is None: return
        self.clear_tree()

        # --- Robustness Check: Prevent errors from columns with no variance ---
        numeric_data = self.data.select_dtypes(include=np.number)
        if numeric_data.shape[1] < 2:
            self.tree.insert("", "end", values=["Korelasyon için en az 2 sayısal sütun gerekli."])
            return

        cols_to_drop = [col for col in numeric_data.columns if numeric_data[col].nunique() == 1]
        data_for_corr = numeric_data.drop(columns=cols_to_drop)
        
        if data_for_corr.shape[1] < 2:
            self.tree.insert("", "end", values=["Korelasyon için yeterli değişkenliğe sahip sütun bulunamadı."])
            return
        # --- End of Check ---
        
        cm = data_for_corr.corr()

        # Populate the Treeview with the correlation matrix
        self.tree["column"] = [""] + list(cm.columns)
        self.tree["show"] = "headings"
        self.tree.heading("", text="")
        self.tree.column("", width=120) # For row headers

        for col in cm.columns:
            self.tree.heading(col, text=col)

        for index, row in cm.iterrows():
            # Format numbers to 2 decimal places for readability
            formatted_row = [f"{val:.2f}" for val in row]
            self.tree.insert("", "end", values=[index] + formatted_row)
        
        # Create and show the clustermap plot in a new window
        try:
            g = sns.clustermap(cm, 
                            method='complete', 
                            cmap='RdBu', 
                            annot=True, 
                            annot_kws={'size': 8},
                            vmin=-1, vmax=1) # Fix color scale
            plt.setp(g.ax_heatmap.get_xticklabels(), rotation=60)
            plt.suptitle('Korelasyon Kümeleme Haritası', y=1.02)
            plt.show()
        except Exception as e:
            messagebox.showerror("Grafik Hatası", f"Korelasyon grafiği çizilemedi: {e}")

    def show_unique(self):
        self.clear_tree()
        self.unique_data = {col: self.data[col].unique() for col in self.data.columns}
        self.tree["columns"] = ["Columns", "Unique Values"]
        self.tree["show"] = "headings"

        self.tree.heading("Columns", text="Columns")
        self.tree.heading("Unique Values", text="Unique Values")

        for col, values in self.unique_data.items():
            limited_values_str = ", ".join(map(str, values[:5])) + ("..." if len(values) > 5 else "")
            self.tree.insert("", "end", values=[col, limited_values_str])

    def show_unique_number(self):
        self.clear_tree()
        unique_counts = self.data.nunique()
        self.tree["columns"] = ["Columns", "Number of Unique Values"]
        self.tree["show"] = "headings"

        self.tree.heading("Columns", text="Columns")
        self.tree.heading("Number of Unique Values", text="Number of Unique Values")

        for col, count in sorted(unique_counts.items(),key=lambda x:x[1]):
            self.tree.insert("", "end", values=[col, count])
    
    def on_double_click_unique(self, event):
        option = self.analysis_var.get()
        if option != "Unique":
            return
        item = self.tree.selection()[0]
        column = self.tree.identify_column(event.x)
        col_idx = int(column.replace("#", "")) - 1
        if col_idx == 1:  # Unique Values column
            col_name = self.tree.item(item, "values")[0]
            full_values = self.unique_data[col_name]
            full_values_str = ", ".join(map(str, full_values))
            messagebox.showinfo(f"Unique Values for {col_name}", full_values_str)
    
    def execute_query(self):
        sort_column = self.sort_combobox.get()
        group_column = self.group_combobox.get()
        filter_column = self.filter_combobox.get()
        op_str = self.filter_condition_combobox.get()

        self.clear_tree()
        self.tree["columns"] = list(self.data.columns)
        self.tree["show"] = "headings"

        operators = {'>': operator.gt,'<': operator.lt,'>=': operator.ge,'<=': operator.le,'==': operator.eq,'!=': operator.ne}

        if sort_column:
            self.data = self.data.sort_values(by=sort_column)
        if group_column:
            filter_value = float(self.filter_value_input.get())
            grouped = self.data.groupby(group_column)
            op_func = operators[op_str]
            self.data = grouped.filter(lambda group: op_func(group[filter_column], filter_value).any())

        for col in self.tree["columns"]:
            self.tree.heading(col, text=col)

        for index, row in self.data.iterrows():
            self.tree.insert("", "end",iid=index, values=list(row))
    
    def save_dataset(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if file_path:
            self.data.to_csv(file_path, index=False)
            messagebox.showinfo("Başarılı", f"Yeni Veriseti {file_path} olarak kaydedildi.")
    #endregion

    #region FEATURE ENGINEERING
    def feature_engineering_page(self):
        self.feature_engineering_frame = tk.Frame(self.root)
        self.feature_engineering_frame.grid(row=1, column=0, padx=10, pady=10, sticky='nsew')

        # === Kontrol Çerçevesi ===
        control_frame = tk.Frame(self.feature_engineering_frame)
        control_frame.grid(row=0, column=0, sticky='w', padx=5, pady=5)

        tk.Label(control_frame, text="İşlem Türü:").grid(row=0, column=0, padx=5, pady=5)
        self.operation_type = tk.StringVar()
        
        # REFAKTÖR EDİLDİ: Operasyonlar ve fonksiyonlar bir sözlükte tutuluyor.
        self.operations = {
            "Matematiksel İşlem": (self.setup_math_ui, self.apply_math_logic),
            "Logaritma": (self.setup_log_ui, self.apply_log_logic),
            "Sayı Karşılaştırma": (self.setup_compare_value_ui, self.apply_compare_value_logic),
            "Sütun Karşılaştırma": (self.setup_compare_cols_ui, self.apply_compare_cols_logic),
            "Mod Alma": (self.setup_mod_ui, self.apply_mod_logic),
            "Shift (Kaydırma)": (self.setup_shift_ui, self.apply_shift_logic),
            "Tarih Ayırma (Date Split)": (self.setup_datesplit_ui, self.apply_datesplit_logic),
            "Kategorik -> Sayısal (CAT2NUM)": (self.setup_cat2num_ui, self.apply_cat2num_logic),
            "Gruplama (Binning)": (self.setup_binning_ui, self.apply_binning_logic),
            "Satır Indexine Göre Gruplama":(self.setup_indexing_ui,self.apply_indexing_logic),
            "Kayar Ortalama (Rolling Mean)": (self.setup_rolling_ui, self.apply_rolling_logic),
            "Kümülatif Toplam (Cumulative Sum)": (self.setup_cumsum_ui, self.apply_cumsum_logic),
            "Etkileşim Terimleri": (self.setup_interaction_ui, self.apply_interaction_logic),
        }

        operation_menu = ttk.OptionMenu(control_frame, self.operation_type, "İşlem Seçin...", *self.operations.keys(), command=self.update_inputs)
        operation_menu.grid(row=0, column=1, padx=5, pady=5)

        # === Dinamik Girdi Çerçevesi ===
        self.input_frame = tk.LabelFrame(self.feature_engineering_frame, text="İşlem Parametreleri", padx=10, pady=10)
        self.input_frame.grid(row=1, column=0, sticky='ew', padx=5, pady=5)

        # === Yeni Sütun ve Uygulama Çerçevesi ===
        action_frame = tk.Frame(self.feature_engineering_frame)
        action_frame.grid(row=2, column=0, sticky='ew', padx=5, pady=5)
        self.new_column_name_label = tk.Label(action_frame, text="Yeni Sütun Adı:")
        self.new_column_name_entry = ttk.Entry(action_frame, width=30)
        self.create_button = ttk.Button(action_frame, text="Uygula", command=self.add_new_column, cursor="hand2")

    def update_inputs(self, selected_operation):
        # Önceki tüm widget'ları temizle
        for widget in self.input_frame.winfo_children():
            widget.destroy()
        
        # Eylem butonlarını gizle/göster
        self.new_column_name_label.grid_forget()
        self.new_column_name_entry.grid_forget()
        self.create_button.grid_forget()

        if selected_operation in self.operations:
            # İlgili UI setup fonksiyonunu çağır
            setup_function = self.operations[selected_operation][0]
            setup_function() # UI'ı oluştur

            # Tarih ayırma hariç diğerlerinde yeni sütun adı ve butonu göster
            if selected_operation != "Tarih Ayırma (Date Split)":
                self.new_column_name_label.grid(row=0, column=0, padx=5, pady=5)
                self.new_column_name_entry.grid(row=0, column=1, padx=5, pady=5)
                self.create_button.grid(row=1, column=0, columnspan=2, pady=10)
            else:
                self.create_button.grid(row=1, column=0, columnspan=2, pady=10)

    # --- Interaction --- 
    def setup_interaction_ui(self):
        """'Etkileşim Terimleri' için arayüzü oluşturur."""
        numeric_cols = self.get_numeric_cols()

        # Sütun 1 seçimi
        tk.Label(self.input_frame, text="Sütun 1:").grid(row=0, column=0, sticky='w', padx=5, pady=2)
        self.inter_col1 = tk.StringVar()
        if not numeric_cols:
            tk.Label(self.input_frame, text="Sayısal sütun bulunamadı.", fg="red").grid(row=0, column=1)
        else:
            ttk.OptionMenu(self.input_frame, self.inter_col1, *numeric_cols).grid(row=0, column=1, sticky='ew', padx=5, pady=2)

        # Sütun 2 seçimi
        tk.Label(self.input_frame, text="Sütun 2:").grid(row=1, column=0, sticky='w', padx=5, pady=2)
        self.inter_col2 = tk.StringVar()
        if not numeric_cols:
            tk.Label(self.input_frame, text="Sayısal sütun bulunamadı.", fg="red").grid(row=1, column=1)
        else:
            ttk.OptionMenu(self.input_frame, self.inter_col2, *numeric_cols).grid(row=1, column=1, sticky='ew', padx=5, pady=2)

        callback = lambda *args: self.generate_and_set_name(
            [self.inter_col1, self.inter_col2], join_char="_x_"
        )
        self.inter_col1.trace_add("write", callback)
        self.inter_col2.trace_add("write", callback)
        
    def apply_interaction_logic(self, new_col_name):
        """İki sayısal sütunu çarparak bir etkileşim terimi oluşturur."""
        col1_name = self.inter_col1.get()
        col2_name = self.inter_col2.get()

        if not all([col1_name, col2_name]):
            raise ValueError("Lütfen her iki sütunu da seçin.")

        col1_data = self.data[col1_name]
        col2_data = self.data[col2_name]

        if not pd.api.types.is_numeric_dtype(col1_data) or not pd.api.types.is_numeric_dtype(col2_data):
            raise TypeError("Etkileşim terimleri için her iki sütun da sayısal olmalıdır.")

        # İki sütunu birbiriyle çarp
        self.data[new_col_name] = col1_data * col2_data

    # --- Cummulatife Sum --- 
    def setup_cumsum_ui(self):
        """'Kümülatif Toplam (Cumulative Sum)' için arayüzü oluşturur."""
        numeric_cols = self.get_numeric_cols()
        
        # Sütun seçimi
        tk.Label(self.input_frame, text="Sütun:").grid(row=0, column=0, sticky='w', padx=5, pady=2)
        self.cumsum_col = tk.StringVar()
        if not numeric_cols:
            tk.Label(self.input_frame, text="Sayısal sütun bulunamadı.", fg="red").grid(row=0, column=1)
        else:
            ttk.OptionMenu(self.input_frame, self.cumsum_col, *numeric_cols).grid(row=0, column=1, sticky='ew', padx=5, pady=2)
            self.cumsum_col.trace_add("write", lambda *args: self.generate_and_set_name(
                [self.cumsum_col], suffix="_cumsum"
            ))

    def apply_cumsum_logic(self, new_col_name):
        """Seçilen sütunun kümülatif toplamını hesaplar."""
        col_name = self.cumsum_col.get()
        if not col_name:
            raise ValueError("Lütfen bir sütun seçin.")

        column_data = self.data[col_name]
        if not pd.api.types.is_numeric_dtype(column_data):
            raise TypeError(f"'{col_name}' sütunu bu işlem için sayısal olmalıdır.")

        # .cumsum() metodu ile birikimli toplamı hesapla
        self.data[new_col_name] = column_data.cumsum()
    # --- Rolling --- 
    def setup_rolling_ui(self):
        """'Kayar Ortalama (Rolling Mean)' işlemi için arayüzü oluşturur."""
        numeric_cols = self.get_numeric_cols()
        
        # --- DEĞİŞİKLİK 1: Spinbox için bir StringVar oluşturun ---
        self.roll_window_var = tk.StringVar(value="2") # Başlangıç değeri 2 olsun

        def update_rolling_name(*args):
            col_name = self.roll_col.get()
            # --- DEĞİŞİKLİK 2: Değeri Spinbox'tan değil, StringVar'dan alın ---
            window_size = self.roll_window_var.get()

            # İki değer de seçiliyse ve geçerliyse yeni bir isim öner
            if col_name and col_name != "Sütun Seçin..." and window_size.isdigit():
                name = f"{col_name}_rollmean_{window_size}"
                self.new_column_name_entry.delete(0, tk.END)
                self.new_column_name_entry.insert(0, name)
            else:
                # Aksi halde öneri kutusunu temizle
                self.new_column_name_entry.delete(0, tk.END)
                    
        # Sütun seçimi
        tk.Label(self.input_frame, text="Sütun:").grid(row=0, column=0, sticky='w', padx=5, pady=2)
        self.roll_col = tk.StringVar()
        if not numeric_cols:
            tk.Label(self.input_frame, text="Sayısal sütun bulunamadı.", fg="red").grid(row=0, column=1)
        else:
            # OptionMenu için bir başlangıç metni eklemek daha kullanıcı dostudur
            cols_with_prompt = ["Sütun Seçin..."] + numeric_cols
            self.roll_col.set(cols_with_prompt[0])
            ttk.OptionMenu(self.input_frame, self.roll_col, *cols_with_prompt).grid(row=0, column=1, sticky='ew', padx=5, pady=2)
            self.roll_col.trace_add("write", update_rolling_name)

        # Pencere boyutunu belirlemek için Spinbox
        tk.Label(self.input_frame, text="Pencere Boyutu:").grid(row=1, column=0, sticky='w', padx=5, pady=2)
        # --- DEĞİŞİKLİK 3: Spinbox'ı `textvariable` ile StringVar'a bağlayın ---
        self.roll_window_spinbox = ttk.Spinbox(self.input_frame, from_=2, to=len(self.data), width=10, 
                                            textvariable=self.roll_window_var)
        self.roll_window_spinbox.grid(row=1, column=1, sticky='w', padx=5, pady=2)

        # --- DEĞİŞİKLİK 4: Eksik olan trace'i StringVar üzerine ekleyin ---
        self.roll_window_var.trace_add("write", update_rolling_name)

    def apply_rolling_logic(self, new_col_name):
        """Seçilen sütun için belirtilen pencere boyutunda kayar ortalama hesaplar."""
        col_name = self.roll_col.get()
        
        try:
            window_size = int(self.roll_window_spinbox.get())
        except (ValueError, TypeError):
            raise ValueError("Pencere boyutu geçerli bir tam sayı olmalıdır.")

        if not col_name:
            raise ValueError("Lütfen bir sütun seçin.")

        column_data = self.data[col_name]
        
        if not pd.api.types.is_numeric_dtype(column_data):
            raise TypeError(f"'{col_name}' sütunu bu işlem için sayısal olmalıdır.")

        # .rolling() metodu ile kayan pencereyi oluşturup .mean() ile ortalamasını alıyoruz.
        # min_periods=1, pencere tam dolmasa bile (serinin başlarında) hesaplama yapılmasını sağlar.
        self.data[new_col_name] = column_data.rolling(window=window_size, min_periods=1).mean()
    # --- Binning ---   
    
        """Sayısal bir sütunu, verilen aralıklara ve etiketlere göre kategorilere ayırır."""
        col_name = self.bin_col.get()
        bins_str = self.bin_bins_entry.get()
        labels_str = self.bin_labels_entry.get()

        if not all([col_name, bins_str, labels_str]):
            raise ValueError("Tüm alanlar doldurulmalıdır.")

        # Girilen metinleri listelere çevir
        try:
            # Aralık sınırlarını float listesine çevir
            bins = [float(b.strip()) for b in bins_str.split(',')]
        except ValueError:
            raise ValueError("Aralık sınırları sadece virgülle ayrılmış sayılar olmalıdır.")
        
        # Etiketleri string listesine çevir
        labels = [label.strip() for label in labels_str.split(',')]

        # **EN ÖNEMLİ KONTROL**: Etiket sayısı, aralık sınırı sayısından her zaman BİR EKSİK olmalıdır.
        # Örneğin, [0, 25, 100] -> 2 aralık demektir ve 2 etiket gerektirir.
        if len(labels) != len(bins) - 1:
            raise ValueError(f"Hata: {len(bins)} adet aralık sınırı girdiniz, bu {len(bins)-1} adet aralık demektir.\n"
                            f"Ancak {len(labels)} adet etiket girdiniz. Lütfen etiket sayısını {len(bins)-1} yapın.")

        # pandas.cut fonksiyonu ile gruplama işlemini yap
        self.data[new_col_name] = pd.cut(self.data[col_name], 
                                        bins=bins, 
                                        labels=labels, 
                                        right=True, # Aralıklar (sol, sağ] şeklinde olur.
                                        include_lowest=True) # En düşük değeri de ilk aralığa dahil et.
    
    # --- Gruplama ---

    def add_bin_row(self):
        """Binning arayüzüne yeni bir aralık/etiket satırı ekler."""
        # Satır için bir çerçeve oluştur
        row_frame = tk.Frame(self.bin_rows_frame)
        row_frame.pack(fill='x', pady=2)

        # Satır içindeki widget'ları oluştur
        tk.Label(row_frame, text="Aralık:").pack(side='left', padx=(0, 5))
        from_entry = ttk.Entry(row_frame, width=8)
        from_entry.pack(side='left')
        tk.Label(row_frame, text="-").pack(side='left', padx=2)
        to_entry = ttk.Entry(row_frame, width=8)
        to_entry.pack(side='left')

        tk.Label(row_frame, text="  Etiket:").pack(side='left', padx=(10, 5))
        label_entry = ttk.Entry(row_frame, width=15)
        label_entry.pack(side='left')

        # Bu satırı silmek için buton
        remove_button = ttk.Button(row_frame, text="X", width=3,
                                command=lambda r=row_frame: self.remove_bin_row(r))
        remove_button.pack(side='right', padx=5)

        # Bu satırın widget'larını ve çerçevesini sakla
        self.bin_rows.append({
            'row_frame': row_frame,
            'from': from_entry,
            'to': to_entry,
            'label': label_entry
        })

    def remove_bin_row(self, row_frame_to_remove):
        """Belirtilen binning satırını arayüzden ve listeden kaldırır."""
        # Silinecek satırı ve verisini bul
        row_to_delete = None
        for row_data in self.bin_rows:
            if row_data['row_frame'] == row_frame_to_remove:
                row_to_delete = row_data
                break
        
        # Eğer bulunduysa, listeden çıkar ve arayüzden yok et
        if row_to_delete:
            self.bin_rows.remove(row_to_delete)
            row_frame_to_remove.destroy()

    def setup_binning_ui(self):
        """Dinamik olarak aralık eklenebilen 'Gruplama (Binning)' arayüzünü oluşturur."""
        numeric_cols = self.get_numeric_cols()

        # Üst Kontrol Çerçevesi (Sütun Seçimi ve Ekle Butonu)
        top_frame = tk.Frame(self.input_frame)
        top_frame.pack(fill='x')

        tk.Label(top_frame, text="Sütun:").pack(side='left')
        self.bin_col = tk.StringVar()
        if not numeric_cols:
            tk.Label(top_frame, text="Sayısal sütun bulunamadı.", fg="red").pack(side='left', padx=5)
        else:
            ttk.OptionMenu(top_frame, self.bin_col, *numeric_cols).pack(side='left', padx=5)
            self.bin_col.trace_add("write", lambda *args: self.generate_and_set_name(
            [self.bin_col], suffix="_binned"
        ))

        # Yeni aralık ekleme butonu
        add_button = ttk.Button(top_frame, text="+ Aralık Ekle", command=self.add_bin_row)
        add_button.pack(side='right')

        # Dinamik olarak eklenecek satırların tutulacağı ana çerçeve
        self.bin_rows_frame = tk.Frame(self.input_frame)
        self.bin_rows_frame.pack(fill='x', pady=5)

        # Bu liste, tüm satırların widget referanslarını tutacak
        self.bin_rows = []

        # Başlangıç olarak bir tane boş satır ekle
        self.add_bin_row()
    
    def apply_binning_logic(self, new_col_name):
        """Dinamik arayüzden gelen verilere göre gruplama yapar.
        Açık uçlu aralıkları ('-' ve '+') doğru şekilde işler. (Nihai Düzeltme)
        """
        col_name = self.bin_col.get()
        if not col_name or col_name == "Sütun Seçin...":
            raise ValueError("Lütfen gruplanacak bir sütun seçin.")
        
        if not self.bin_rows:
            raise ValueError("Lütfen en az bir aralık ve etiket tanımlayın.")

        labels = []
        numeric_edges = set()
        # --- YENİ --- : Sonsuz sınırları takip etmek için bayraklar
        has_lower_inf = False
        has_upper_inf = False

        for i, row_data in enumerate(self.bin_rows, 1):
            from_str = row_data['from'].get().strip()
            to_str = row_data['to'].get().strip()
            label_str = row_data['label'].get().strip()

            if not all([from_str, to_str, label_str]):
                raise ValueError(f"{i}. satırdaki tüm alanlar (Başlangıç, Bitiş, Etiket) doldurulmalıdır.")

            try:
                if from_str == '-':
                    has_lower_inf = True
                    numeric_edges.add(float(to_str))
                else:
                    numeric_edges.add(float(from_str))

                if to_str == '+':
                    has_upper_inf = True
                    numeric_edges.add(float(from_str))
                else:
                    numeric_edges.add(float(to_str))
            except ValueError:
                raise ValueError(f"{i}. satırdaki '{from_str}' veya '{to_str}' değeri geçersiz.\n"
                                "Değerler sayısal veya tek başına '-' / '+' olmalıdır.")
            
            if from_str != '-' and to_str != '+':
                if float(from_str) >= float(to_str):
                    raise ValueError(f"{i}. satırdaki aralık hatalı: Başlangıç değeri bitiş değerinden büyük veya eşit olamaz.")

            labels.append(label_str)

        # --- YENİ MANTIK ---
        # Son 'bins' listesini oluştur
        final_bins = sorted(list(numeric_edges))

        if has_lower_inf:
            # Başına negatif sonsuz ekle
            final_bins.insert(0, -np.inf)
        
        if has_upper_inf:
            # Sonuna pozitif sonsuz ekle
            final_bins.append(np.inf)

        # yinelenen elemanları temizlemek için (örn: -inf, 10, 10 -> -inf, 10)
        final_bins = sorted(list(set(final_bins)))


        if len(labels) != len(final_bins) - 1:
            raise ValueError(f"Tanımladığınız aralıklar birbiriyle tutarlı değil veya arada boşluk var.\n"
                            f"Oluşturulan {len(final_bins)} sınır, {len(final_bins)-1} adet etiket gerektiriyor ama siz {len(labels)} adet etiket girdiniz.")

        self.data[new_col_name] = pd.cut(self.data[col_name],
                                        bins=final_bins,
                                        labels=labels,
                                        right=True,
                                        include_lowest=True)
   
   # --- Indexe Göre Gruplama ---
    def setup_indexing_ui(self):
        """Dinamik olarak indeksleme kuralı eklenebilen arayüzü oluşturur."""
        # Üst Kontrol Çerçevesi (+ Kural Ekle butonu ve Kalanlar Etiketi)
        top_frame = tk.Frame(self.input_frame)
        top_frame.pack(fill='x')

        # Kalanlar için etiket (varsayılan grup)
        tk.Label(top_frame, text="Kalanlar İçin Etiket:").pack(side='left', padx=(0, 5))
        self.index_default_label = ttk.Entry(top_frame, width=15)
        self.index_default_label.pack(side='left')
        # Yeni sütun adı için öneri oluştur

        # Yeni kural ekleme butonu
        add_button = ttk.Button(top_frame, text="+ Kural Ekle", command=self.add_index_row)
        add_button.pack(side='right')

        # Dinamik olarak eklenecek kural satırlarının tutulacağı ana çerçeve
        self.index_rows_frame = tk.Frame(self.input_frame)
        self.index_rows_frame.pack(fill='x', pady=5)

        # Bu liste, tüm kural satırlarının widget referanslarını tutacak
        self.index_rows = []

        # Başlangıç olarak bir tane boş kural satırı ekle
        self.add_index_row()

    def add_index_row(self):
        """İndeksleme arayüzüne yeni bir kural satırı (Satır No / Etiket) ekler."""
        row_frame = tk.Frame(self.index_rows_frame)
        row_frame.pack(fill='x', pady=2)

        tk.Label(row_frame, text="Satır Numarasına Kadar:").pack(side='left', padx=(0, 5))
        index_entry = ttk.Entry(row_frame, width=10)
        index_entry.pack(side='left')

        tk.Label(row_frame, text="  Etiket:").pack(side='left', padx=(10, 5))
        label_entry = ttk.Entry(row_frame, width=15)
        label_entry.pack(side='left')

        # Bu satırı silmek için buton
        remove_button = ttk.Button(row_frame, text="X", width=3,
                                command=lambda r=row_frame: self.remove_index_row(r))
        remove_button.pack(side='right', padx=5)

        # Bu satırın widget'larını ve çerçevesini sakla
        self.index_rows.append({
            'row_frame': row_frame,
            'index': index_entry,
            'label': label_entry
        })

    def remove_index_row(self, row_frame_to_remove):
        """Belirtilen indeksleme kuralı satırını arayüzden ve listeden kaldırır."""
        row_to_delete = next((row for row in self.index_rows if row['row_frame'] == row_frame_to_remove), None)
        
        if row_to_delete:
            self.index_rows.remove(row_to_delete)
            row_frame_to_remove.destroy()

    def apply_indexing_logic(self, new_col_name):
        if not self.index_rows:
            raise ValueError("Lütfen en az bir gruplama kuralı tanımlayın.")
        
        default_label = self.index_default_label.get().strip()
        if not default_label:
            raise ValueError("Lütfen 'Kalanlar İçin Etiket' alanını doldurun.")

        rules = []
        # Kuralları arayüzden topla ve doğrula
        for i, row_data in enumerate(self.index_rows, 1):
            index_str = row_data['index'].get().strip()
            label_str = row_data['label'].get().strip()

            if not index_str or not label_str:
                raise ValueError(f"{i}. satırdaki tüm alanlar (Satır Numarası, Etiket) doldurulmalıdır.")
            
            try:
                # Satır numaraları 0'dan başladığı için kullanıcı 123 girdiğinde 122. indekse kadar demek
                # Ancak kafa karıştırmamak için <= kullanacağız, bu yüzden -1 yapmaya gerek yok.
                index_val = int(index_str)
                if index_val < 0:
                    raise ValueError
            except ValueError:
                raise ValueError(f"{i}. satırdaki 'Satır Numarası' geçerli bir pozitif tam sayı olmalıdır.")
            
            rules.append((index_val, label_str))

        # Kuralları satır numarasına göre küçükten büyüğe sırala (çok önemli!)
        rules.sort(key=lambda x: x[0])
        
        # Aynı satır numarasının birden fazla kuralda kullanılmasını engelle
        if len(set(r[0] for r in rules)) != len(rules):
            raise ValueError("Aynı satır numarası birden fazla kuralda kullanılamaz.")

        # numpy.select için koşul ve seçim listelerini oluştur
        conditions = [self.data.index <= r[0] for r in rules]
        choices = [r[1] for r in rules]

        # np.select'i kullanarak yeni sütunu oluştur
        # Koşulları sırayla kontrol eder, ilk uyanı uygular ve durur.
        # Hiçbiri uymazsa 'default' değeri atanır.
        self.data[new_col_name] = np.select(conditions, choices, default=default_label)
    # --- Mod Alma --- 
    def setup_mod_ui(self):
        """'Mod Alma' işlemi için arayüzü oluşturur."""
        # Sadece sayısal sütunları al
        numeric_cols = self.get_numeric_cols()
        
        # --- DEĞİŞİKLİK 1: Spinbox için bir StringVar oluşturun ---
        self.mod_divisor_var = tk.StringVar(value="1") # Başlangıç değeri ata

        def update_mod_name(*args):
            col_name = self.mod_col.get()
            # --- DEĞİŞİKLİK 2: Değeri Spinbox'tan değil, StringVar'dan alın ---
            divisor = self.mod_divisor_var.get()

            # İki değer de seçiliyse ve geçerliyse yeni bir isim öner
            if col_name and divisor and col_name != "Sütun Seçin..." and divisor.isdigit() and int(divisor) > 0:
                name = f"{col_name}_mod_{divisor}"
                self.new_column_name_entry.delete(0, tk.END)
                self.new_column_name_entry.insert(0, name)
            else:
                # Aksi halde öneri kutusunu temizle
                self.new_column_name_entry.delete(0, tk.END)

        # Sütun seçimi
        tk.Label(self.input_frame, text="Sütun:").grid(row=0, column=0, sticky='w', padx=5, pady=2)
        self.mod_col = tk.StringVar()
        if not numeric_cols:  # Eğer hiç sayısal sütun yoksa
            tk.Label(self.input_frame, text="Sayısal sütun bulunamadı.", fg="red").grid(row=0, column=1)
        else:
            # Örnekte OptionMenu'nün varsayılan değer alması için ilk elemanı set ediyoruz.
            self.mod_col.set(numeric_cols[0]) 
            ttk.OptionMenu(self.input_frame, self.mod_col, *numeric_cols).grid(row=0, column=1, sticky='ew', padx=5, pady=2)
            
        # Bölücü (Divisor) için giriş
        tk.Label(self.input_frame, text="Bölücü:").grid(row=1, column=0, sticky='w', padx=5, pady=2)
        # --- DEĞİŞİKLİK 3: Spinbox'ı `textvariable` ile StringVar'a bağlayın ---
        self.mod_divisor = tk.Spinbox(self.input_frame, from_=1, to=1000, width=10, 
                                      textvariable=self.mod_divisor_var) # 0'a bölme hatasını önlemek için 1'den başlat
        self.mod_divisor.grid(row=1, column=1, sticky='w', padx=5, pady=2)      
        
        # Değişkenler üzerindeki değişiklikleri izle
        self.mod_col.trace_add("write", update_mod_name)
        # --- DEĞİŞİKLİK 4: Hatalı .trace satırını düzeltin ve StringVar'ı izleyin ---
        self.mod_divisor_var.trace_add("write", update_mod_name)
    
    def apply_mod_logic(self, new_col_name):
        """Seçilen sütunun belirtilen sayıya bölümünden kalanın 0 olup olmadığını kontrol eder (1/0)."""
        col_name = self.mod_col.get()
        
        try:
            divisor = int(self.mod_divisor.get())
        except ValueError:
            raise ValueError("Bölücü geçerli bir tam sayı olmalıdır.")

        if not col_name:
            raise ValueError("Lütfen bir sütun seçin.")
        
        if divisor == 0:
            raise ValueError("Bölücü 0 olamaz.")
            
        column_data = self.data[col_name]
        
        # Sütunun sayısal olduğunu bir kez daha kontrol edelim
        if not pd.api.types.is_numeric_dtype(column_data):
            raise TypeError(f"'{col_name}' sütunu mod alma işlemi için sayısal olmalıdır.")

        # Mantık: Sütundaki değerin bölenle modu 0 ise 1, değilse 0 ata.
        # Bu, "bu sayıya tam bölünebilir mi?" sorusuna yanıt veren bir özellik oluşturur.
        self.data[new_col_name] = np.where(column_data % divisor == 0, 1, 0)
    
    # --- Column Compare (Sütun Karşılaştırma) ---
    def setup_compare_cols_ui(self):
        def update_compare_cols_name(*args):
            col1 = self.comp_cols_col1.get()
            op_symbol = self.comp_cols_op.get()
            col2 = self.comp_cols_col2.get()

            # Tüm seçimler yapıldıysa isim oluştur
            if all([col1, op_symbol, col2]) and "Seçin" not in col1 and "Seçin" not in op_symbol:
                # Operatör sembollerini dosya/sütun adlarına uygun metinlere çevir
                op_map = {
                    '>': 'gt',  # greater than
                    '<': 'lt',  # less than
                    '==': 'eq', # equal
                    '!=': 'ne', # not equal
                    '>=': 'ge', # greater or equal
                    '<=': 'le'  # less or equal
                }
                op_short_name = op_map.get(op_symbol, "cmp") # Eşleşmezse 'cmp' kullan
                
                name = f"{col1}_{op_short_name}_{col2}"
                self.new_column_name_entry.delete(0, tk.END)
                self.new_column_name_entry.insert(0, name)
            else:
                self.new_column_name_entry.delete(0, tk.END)
        # Sütun 1 seçimi
        tk.Label(self.input_frame, text="Sütun 1:").grid(row=0, column=0, sticky='w', padx=5, pady=2)
        self.comp_cols_col1 = tk.StringVar()
        ttk.OptionMenu(self.input_frame, self.comp_cols_col1, *self.data.columns).grid(row=0, column=1, sticky='ew', padx=5, pady=2)

        # Koşul (operatör) seçimi
        tk.Label(self.input_frame, text="Koşul:").grid(row=1, column=0, sticky='w', padx=5, pady=2)
        self.comp_cols_op = tk.StringVar()
        # Eşit değil, büyük-eşit, küçük-eşit operatörleri eklendi
        ops_list = ['>', '<', '==', '!=', '>=', '<=']
        ttk.OptionMenu(self.input_frame, self.comp_cols_op, *ops_list).grid(row=1, column=1, sticky='ew', padx=5, pady=2)

        # Sütun 2 seçimi
        tk.Label(self.input_frame, text="Sütun 2:").grid(row=2, column=0, sticky='w', padx=5, pady=2)
        self.comp_cols_col2 = tk.StringVar()
        ttk.OptionMenu(self.input_frame, self.comp_cols_col2, *self.data.columns).grid(row=2, column=1, sticky='ew', padx=5, pady=2)
         
        self.comp_cols_col1.trace_add("write", update_compare_cols_name)
        self.comp_cols_op.trace_add("write", update_compare_cols_name)
        self.comp_cols_col2.trace_add("write", update_compare_cols_name)   
        # Sonuç değerleri için girişler
        tk.Label(self.input_frame, text="Doğruysa Değer:").grid(row=3, column=0, sticky='w', padx=5, pady=2)
        self.comp_cols_true_val = ttk.Entry(self.input_frame)
        self.comp_cols_true_val.grid(row=3, column=1, sticky='ew', padx=5, pady=2)
        self.comp_cols_true_val.insert(0, "1") # Varsayılan değer

        tk.Label(self.input_frame, text="Yanlışsa Değer:").grid(row=4, column=0, sticky='w', padx=5, pady=2)
        self.comp_cols_false_val = ttk.Entry(self.input_frame)
        self.comp_cols_false_val.grid(row=4, column=1, sticky='ew', padx=5, pady=2)
        self.comp_cols_false_val.insert(0, "0") # Varsayılan değer

    def apply_compare_cols_logic(self, new_col_name):
        """İki sütunu karşılaştırır ve np.where ile yeni bir sütun oluşturur (güvenli ve hızlı)."""
        col1_name = self.comp_cols_col1.get()
        op_str = self.comp_cols_op.get()
        col2_name = self.comp_cols_col2.get()
        true_val = self.comp_cols_true_val.get()
        false_val = self.comp_cols_false_val.get()

        if not all([col1_name, op_str, col2_name, true_val, false_val]):
            raise ValueError("Tüm alanlar doldurulmalıdır.")

        # Operatör metnini gerçek fonksiyona çeviren sözlük
        ops = {
            '>': operator.gt,
            '<': operator.lt,
            '==': operator.eq,
            '!=': operator.ne,
            '>=': operator.ge,
            '<=': operator.le
        }
        op_func = ops[op_str]

        # Koşulu oluştur
        condition = op_func(self.data[col1_name], self.data[col2_name])

        # np.where, satır satır apply metodundan çok daha hızlıdır.
        self.data[new_col_name] = np.where(condition, true_val, false_val)
    
    def get_numeric_cols(self):
        return self.data.select_dtypes(include=np.number).columns.tolist()

    def get_categorical_cols(self):
        return self.data.select_dtypes(include=['object', 'category']).columns.tolist()

    # --- Matematiksel İşlem ---
    def setup_math_ui(self):
        numeric_cols = self.get_numeric_cols()
        tk.Label(self.input_frame, text="Sütun 1:").grid(row=0, column=0, sticky='w')
        self.math_col1 = tk.StringVar()
        ttk.OptionMenu(self.input_frame, self.math_col1, *numeric_cols).grid(row=0, column=1, sticky='ew')
        
        tk.Label(self.input_frame, text="İşlem:").grid(row=1, column=0, sticky='w')
        self.math_op = tk.StringVar()
        ttk.OptionMenu(self.input_frame, self.math_op, "+ (Toplama)", "- (Çıkarma)", "* (Çarpma)", "/ (Bölme)").grid(row=1, column=1, sticky='ew')

        tk.Label(self.input_frame, text="Sütun 2:").grid(row=2, column=0, sticky='w')
        self.math_col2 = tk.StringVar()
        ttk.OptionMenu(self.input_frame, self.math_col2, *numeric_cols).grid(row=2, column=1, sticky='ew')
        
        def update_math_name(*args):
            c1 = self.math_col1.get()
            c2 = self.math_col2.get()
            op_long = self.math_op.get()

            if not all([c1, c2, op_long]):
                self.new_column_name_entry.delete(0, tk.END)
                return

            op_map = {"+ (Toplama)": "plus", "- (Çıkarma)": "minus", "* (Çarpma)": "times", "/ (Bölme)": "divby"}
            op_short = op_map.get(op_long, "op")
            
            name = f"{c1}_{op_short}_{c2}"
            self.new_column_name_entry.delete(0, tk.END)
            self.new_column_name_entry.insert(0, name)

        self.math_col1.trace_add("write", update_math_name)
        self.math_col2.trace_add("write", update_math_name)
        self.math_op.trace_add("write", update_math_name)

    def apply_math_logic(self, new_col_name):
        ops = {"+ (Toplama)": operator.add, "- (Çıkarma)": operator.sub, "* (Çarpma)": operator.mul, "/ (Bölme)": operator.truediv}
        op_func = ops[self.math_op.get()]
        self.data[new_col_name] = op_func(self.data[self.math_col1.get()], self.data[self.math_col2.get()])

    # --- Logaritma ---
    def setup_log_ui(self):
        tk.Label(self.input_frame, text="Sütun:").grid(row=0, column=0, sticky='w')
        self.log_col = tk.StringVar()
        ttk.OptionMenu(self.input_frame, self.log_col, *self.get_numeric_cols()).grid(row=0, column=1, sticky='ew')
        self.log_col.trace_add("write", lambda *args: self.generate_and_set_name([self.log_col], prefix="log_"))

    def apply_log_logic(self, new_col_name):
        col = self.log_col.get()
        if (self.data[col] <= 0).any():
            raise ValueError("Logaritma işlemi için sütundaki tüm değerler 0'dan büyük olmalıdır.")
        self.data[new_col_name] = np.log(self.data[col])

    # --- Sayı Karşılaştırma ---
    def setup_compare_value_ui(self):
        def update_compare_value_name(*args):
            col = self.comp_val_col.get()
            op = self.comp_val_op.get()
            val = self.comp_val_value.get()

            # Generate a name if all selections are valid
            if all([col, op, val]) and "Seçin" not in col and "Seçin" not in op:
                # Map operator symbols to text for cleaner column names
                op_map = {
                    '>': 'gt', '<': 'lt', '==': 'eq',
                    '!=': 'ne', '>=': 'ge', '<=': 'le'
                }
                op_short = op_map.get(op, "cmp")
                
                # Clean the value for use in a column name
                val_clean = "".join(c for c in val if c.isalnum() or c in '._-')
                
                name = f"{col}_{op_short}_{val_clean}"
                self.new_column_name_entry.delete(0, tk.END)
                self.new_column_name_entry.insert(0, name)
            else:
                self.new_column_name_entry.delete(0, tk.END)
                
        tk.Label(self.input_frame, text="Sütun:").grid(row=0, column=0, sticky='w')
        self.comp_val_col = tk.StringVar()
        ttk.OptionMenu(self.input_frame, self.comp_val_col, *self.get_numeric_cols()).grid(row=0, column=1, sticky='ew')
        
        tk.Label(self.input_frame, text="Koşul:").grid(row=1, column=0, sticky='w')
        self.comp_val_op = tk.StringVar()
        ttk.OptionMenu(self.input_frame, self.comp_val_op, '>', '<', '>=', '<=', '==', '!=').grid(row=1, column=1, sticky='ew')
        
        tk.Label(self.input_frame, text="Değer:").grid(row=2, column=0, sticky='w')
        self.comp_val_value = ttk.Entry(self.input_frame)
        self.comp_val_value.grid(row=2, column=1, sticky='ew')
        
        self.comp_val_col.trace_add("write", update_compare_value_name)
        self.comp_val_op.trace_add("write", update_compare_value_name)
        self.comp_val_value.bind("<KeyRelease>", update_compare_value_name) 
            
        tk.Label(self.input_frame, text="Doğruysa / Yanlışsa (örn: 1,0):").grid(row=3, column=0, sticky='w')
        self.comp_val_labels = ttk.Entry(self.input_frame)
        self.comp_val_labels.grid(row=3, column=1, sticky='ew')
        
    def apply_compare_value_logic(self, new_col_name):
        try:
            # Gerekli girdileri al
            col = self.comp_val_col.get()
            op = self.comp_val_op.get()
            # Değerin sayısal olduğundan emin ol
            val = float(self.comp_val_value.get())
            labels_input = self.comp_val_labels.get().strip()

            # Koşulun metin halini oluştur (eval ile kullanılacak)
            condition_str = f"self.data['{col}'] {op} {val}"
            
            # Eğer özel komut 'x' girildiyse satırları sil
            if labels_input.lower() == 'x':
                original_row_count = len(self.data)

                # Koşulu sağlayan satırların indeksini bul
                indices_to_drop = self.data[eval(condition_str)].index
                
                if len(indices_to_drop) == 0:
                    messagebox.showinfo("Bilgi", "Belirtilen koşulu sağlayan satır bulunamadı.")
                    return

                # Bulunan indekslerdeki satırları DataFrame'den sil
                self.data.drop(indices_to_drop, inplace=True)
                
                rows_deleted = original_row_count - len(self.data)
                
                # Kullanıcıya bilgi ver
                messagebox.showinfo(
                    "İşlem Başarılı",
                    f"{rows_deleted} adet koşulu sağlayan satır silindi."
                )

            # 'x' girilmediyse, eski "yeni sütun oluşturma" mantığını çalıştır
            else:
                true_val, false_val = labels_input.split(',')
                
                # np.where ile yeni sütunu oluştur
                self.data[new_col_name] = np.where(
                    eval(condition_str), 
                    true_val.strip(), 
                    false_val.strip()
                )
                messagebox.showinfo(
                    "İşlem Başarılı",
                    f"'{new_col_name}' adlı yeni sütun başarıyla oluşturuldu."
                )

        except ValueError:
            messagebox.showerror(
                "Girdi Hatası",
                "Lütfen 'Değer' alanına geçerli bir sayı, 'Doğruysa/Yanlışsa' alanına ise '1,0' gibi virgülle ayrılmış iki değer veya satır silmek için 'x' girin."
            )
        except Exception as e:
            messagebox.showerror("Hata", f"İşlem sırasında bir hata oluştu: {e}")
        
    # --- CAT2NUM ---
    def setup_cat2num_ui(self):
        """'Kategorik -> Sayısal (CAT2NUM)' için arayüzü oluşturur (Düzeltilmiş Sıralama)."""
        tk.Label(self.input_frame, text="Sütun:").grid(row=0, column=0, sticky='w', padx=5, pady=2)

        # 1. ÖNCE: Callback'in ihtiyaç duyacağı Frame'i ve sözlüğü oluşturun.
        # Bu, callback tetiklendiğinde bu widget'ların var olmasını garanti eder.
        self.cat_mapping_frame = tk.Frame(self.input_frame)
        self.cat_mapping_frame.grid(row=1, column=0, columnspan=2, pady=(10, 0), sticky='ew')
        self.cat_mapping_entries = {}

        # 2. SONRA: Callback'i tetikleyebilecek olan StringVar ve OptionMenu'yü oluşturun.
        self.cat_column = tk.StringVar()
        categorical_cols = self.get_categorical_cols()
        
        # Kullanıcıya yol göstermek için varsayılan bir metin eklemek iyi bir pratiktir.
        initial_text = "Sütun Seçin..."
        # Eğer kategorik sütun yoksa menü boş kalmasın diye kontrol
        if not categorical_cols:
            categorical_cols = [initial_text]
        
        menu = ttk.OptionMenu(self.input_frame, self.cat_column, initial_text, *categorical_cols)
        menu.grid(row=0, column=1, sticky='ew', padx=5, pady=2)

        # 3. EN SON: İzleyiciyi ekleyin.
        # Artık bu tetiklendiğinde, self.cat_mapping_frame'in var olduğundan eminiz.
        self.cat_column.trace_add("write", self.on_cat_column_select)
        
    def on_cat_column_select(self, *args):
        # (Bu fonksiyon önceki cevaptaki gibi kalabilir, değişiklik yok)
        self.generate_and_set_name([self.cat_column], suffix="_encoded")
        for widget in self.cat_mapping_frame.winfo_children(): widget.destroy()
        self.cat_mapping_entries = {}
        column_name = self.cat_column.get()
        if not column_name: return
        unique_values = self.data[column_name].unique()
        for i, value in enumerate(unique_values):
            tk.Label(self.cat_mapping_frame, text=f"{value}:").grid(row=i, column=0, sticky='e')
            entry = ttk.Entry(self.cat_mapping_frame, width=10)
            entry.grid(row=i, column=1, sticky='w')
            self.cat_mapping_entries[value] = entry
            
    def apply_cat2num_logic(self, new_col_name):
        col = self.cat_column.get()
        final_map = {}
        for category, entry_widget in self.cat_mapping_entries.items():
            value_str = entry_widget.get()
            if not value_str: raise ValueError(f"'{category}' için bir sayı girmelisiniz.")
            final_map[category] = pd.to_numeric(value_str)
        self.data[new_col_name] = self.data[col].map(final_map)

    # --- Shift (Kaydırma) ---
    def setup_shift_ui(self):
        # --- DEĞİŞİKLİK 1: Spinbox için bir StringVar oluşturun ---
        self.shift_periods_var = tk.StringVar(value="1") # Başlangıç değeri ata

        def update_shift_name(*args):
            col_name = self.shift_col.get()
            # --- DEĞİŞİKLİK 2: Değeri Spinbox'tan değil, StringVar'dan alın ---
            periods = self.shift_periods_var.get()

            # Her iki seçim de geçerliyse bir isim oluştur
            # 'periods'un boş veya sadece '-' gibi geçersiz bir durumda olmadığını kontrol et
            if col_name and "Seçin" not in col_name and periods and periods != '-':
                try:
                    # Sayısal bir değer olduğundan emin ol
                    int(periods) 
                    name = f"{col_name}_shifted_{periods}"
                    self.new_column_name_entry.delete(0, tk.END)
                    self.new_column_name_entry.insert(0, name)
                except ValueError:
                    # Kullanıcı henüz geçerli bir sayı yazmadıysa (örn. boş) temizle
                    self.new_column_name_entry.delete(0, tk.END)
            else:
                self.new_column_name_entry.delete(0, tk.END)
                
        # Sütun seçimi
        tk.Label(self.input_frame, text="Sütun:").grid(row=0, column=0, sticky='w', padx=5, pady=2)
        self.shift_col = tk.StringVar()
        # OptionMenu'ye başlangıçta gösterilecek bir metin eklemek iyi bir pratiktir
        columns_with_prompt = ["Sütun Seçin..."] + list(self.data.columns)
        self.shift_col.set(columns_with_prompt[0])
        ttk.OptionMenu(self.input_frame, self.shift_col, *columns_with_prompt).grid(row=0, column=1, sticky='ew', padx=5, pady=2)
        
        # Kaydırma Periyodu
        tk.Label(self.input_frame, text="Kaydırma Periyodu:").grid(row=1, column=0, sticky='w', padx=5, pady=2)
        # --- DEĞİŞİKLİK 3: Spinbox'ı `textvariable` ile StringVar'a bağlayın ---
        self.shift_periods = tk.Spinbox(self.input_frame, from_=-100, to=100, width=8, 
                                        textvariable=self.shift_periods_var)
        self.shift_periods.grid(row=1, column=1, sticky='w', padx=5, pady=2)
        
        # Değişkenler üzerindeki değişiklikleri izle
        self.shift_col.trace_add("write", update_shift_name)
        # --- DEĞİŞİKLİK 4: Spinbox'ın StringVar'ını izlemeye alın ---
        self.shift_periods_var.trace_add("write", update_shift_name)

    def apply_shift_logic(self, new_col_name):
        periods = int(self.shift_periods.get())
        self.data[new_col_name] = self.data[self.shift_col.get()].shift(periods=periods)
    
    # --- DateSplit (Tarih Ayırma) ---
    def setup_datesplit_ui(self):
        for widget in self.input_frame.winfo_children():
            widget.destroy()

        tk.Label(self.input_frame, text="Tarih Sütunu:").grid(row=0, column=0, sticky='w', padx=5, pady=5)
        self.date_col = tk.StringVar()
        
        date_like_cols = [col for col in self.data.columns if pd.api.types.is_datetime64_any_dtype(self.data[col]) or pd.api.types.is_string_dtype(self.data[col])]
        if not date_like_cols:
            tk.Label(self.input_frame, text="Uygun tarih sütunu bulunamadı.", fg="red").grid(row=0, column=1)
            return
            
        ttk.OptionMenu(self.input_frame, self.date_col, date_like_cols[0], *date_like_cols).grid(row=0, column=1, sticky='ew', padx=5)
        
        features_frame = tk.LabelFrame(self.input_frame, text="Çıkarılacak Özellikler")
        features_frame.grid(row=1, column=0, columnspan=2, sticky='ew', padx=5, pady=5)
        
        self.date_features_vars = {}
        features = {
            "Yıl": ("year", True),
            "Ay": ("month", True),
            "Gün": ("day", True),
            "Saat": ("hour", False),
            "Dakika": ("minute", False),
            "Saniye": ("second", False),
            "Haftanın Günü": ("dayofweek", False),
            "Yılın Haftası": ("weekofyear", False),
            "Çeyrek": ("quarter", False)
        }
        
        col_count = 0
        row_count = 0
        for display_name, (var_name, default_state) in features.items():
            var = tk.BooleanVar(value=default_state)
            self.date_features_vars[var_name] = var
            chk = tk.Checkbutton(features_frame, text=display_name, variable=var)
            chk.grid(row=row_count, column=col_count, sticky='w', padx=5)
            
            col_count += 1
            if col_count >= 3: 
                col_count = 0
                row_count += 1
        
    def apply_datesplit_logic(self):
        date_col = self.date_col.get()
        if not date_col:
            messagebox.showwarning("Eksik Bilgi", "Lütfen bir tarih sütunu seçin.")
            return

        if not any(var.get() for var in self.date_features_vars.values()):
            messagebox.showwarning("Seçim Yapılmadı", "Lütfen en az bir özellik seçin.")
            return

        original_series = self.data[date_col].copy()

        try:
            converted_series = pd.to_datetime(self.data[date_col], 
                                            errors='coerce', 
                                            infer_datetime_format=True, 
                                            utc=True)
            
            nan_count = converted_series.isnull().sum()
            total_count = len(self.data[date_col])

            if nan_count == total_count:
                self.data[date_col] = original_series
                messagebox.showerror("Başarısız", f"'{date_col}' sütunundaki tarih formatı tanınamadı.")
                return

            self.data[date_col] = converted_series
            
            feature_extractors = {
                "year": lambda s: s.dt.year,
                "month": lambda s: s.dt.month,
                "day": lambda s: s.dt.day,
                "hour": lambda s: s.dt.hour,
                "minute": lambda s: s.dt.minute,
                "second": lambda s: s.dt.second,
                "dayofweek": lambda s: s.dt.dayofweek,
                "weekofyear": lambda s: s.dt.isocalendar().week,
                "quarter": lambda s: s.dt.quarter
            }

            extracted_features_count = 0
            for feature_name, var in self.date_features_vars.items():
                if var.get(): 
                    new_col_name = f'{date_col}_{feature_name}'
                    self.data[new_col_name] = feature_extractors[feature_name](self.data[date_col])
                    extracted_features_count += 1

            if nan_count > 0:
                messagebox.showwarning("Kısmen Başarılı", 
                                    f"{extracted_features_count} özellik ayrıldı.\n"
                                    f"{total_count} değerden {nan_count} tanesi tanınamadığı için 'NaT' olarak işaretlendi.")
            else:
                messagebox.showinfo("Başarılı", f"Seçilen {extracted_features_count} özellik başarıyla ayrıldı.")

        except Exception as e:
            self.data[date_col] = original_series
            messagebox.showerror("Hata", f"Beklenmedik bir hata oluştu: {e}")

    # Sütun Ekleme
    def add_new_column(self):
        """Ana uygulama butonu. İlgili mantık fonksiyonunu çağırır."""
        selected_operation = self.operation_type.get()
        
        if selected_operation not in self.operations:
            messagebox.showwarning("Geçersiz İşlem", "Lütfen listeden bir işlem türü seçin.")
            return

        try:
            apply_function = self.operations[selected_operation][1]
            
            # Tarih ayırma özel bir durum, kendi mesajını ve mantığını yönetiyor
            if selected_operation == "Tarih Ayırma (Date Split)":
                apply_function()
            else:
                new_col_name = self.new_column_name_entry.get()
                if not new_col_name:
                    raise ValueError("Yeni sütun adı boş bırakılamaz.")
                if new_col_name in self.data.columns:
                    raise ValueError(f"'{new_col_name}' adında bir sütun zaten mevcut.")
                
                apply_function(new_col_name) # Mantık fonksiyonunu çalıştır
                messagebox.showinfo("Başarılı", f"'{new_col_name}' adlı yeni sütun başarıyla eklendi.")
            
            self.show_raw_data() # Veri tablosunu güncelle
            # OptionMenu'leri de yeni sütunlarla güncellemek gerekebilir
            # self.update_all_option_menus() 

        except Exception as e:
            messagebox.showerror("Hata", f"İşlem sırasında bir hata oluştu:\n{e}")
  
    def generate_and_set_name(self, col_vars, prefix="", suffix="", join_char="_x_"):
        try:
            # Değeri olan (seçim yapılmış) StringVar'lardan sütun isimlerini al
            cols = [var.get() for var in col_vars if var.get() and var.get() != "Sütun Seçin..."]

            # Eğer hiçbir sütun seçilmemişse, öneri kutusunu temizle
            if not cols:
                self.new_column_name_entry.delete(0, tk.END)
                return

            # Sütun isimlerini birleştir
            blended_name = join_char.join(cols)

            # Ön ek ve son ekleri ekle
            final_name = f"{prefix}{blended_name}{suffix}"

            # Entry widget'ını güncelle
            self.new_column_name_entry.delete(0, tk.END)
            self.new_column_name_entry.insert(0, final_name)

        except Exception as e:
            # Olası bir hata durumunda programın çökmesini engelle
            print(f"İsimlendirme hatası: {e}")
    
    #endregion
    
    #region HYPOTESIS TEST
    def hypotesis_tests_page(self):
        self.hypotesis_tests_frame = tk.Frame(self.root)
        self.hypotesis_tests_frame.grid(row=1, column=0, padx=10, pady=10, sticky='w')

        tk.Label(self.hypotesis_tests_frame, text="Birinci Sütunu Seçin:").grid(row=3, column=0, padx=5, pady=5, sticky='w')
        self.col1 = tk.StringVar()
        self.col1_menu = tk.OptionMenu(self.hypotesis_tests_frame, self.col1, *self.data.columns.tolist())
        self.col1_menu.grid(row=3, column=1, padx=5, pady=5, sticky='w')

        tk.Label(self.hypotesis_tests_frame, text="İkinci Sütunu Seçin:").grid(row=4, column=0, padx=5, pady=5, sticky='w')
        self.col2 = tk.StringVar()
        self.col2_menu = tk.OptionMenu(self.hypotesis_tests_frame, self.col2, *self.data.columns.tolist())
        self.col2_menu.grid(row=4, column=1, padx=5, pady=5, sticky='w')

        self.apply_hypotesis_test_button = tk.Button(
            self.hypotesis_tests_frame, text="Sonuç Gör", command=self.hypothesis_testing, cursor="hand2"
        )
        self.apply_hypotesis_test_button.grid(row=5, column=0, padx=5, pady=10, sticky='ne')

        self.status_label = tk.Label(self.hypotesis_tests_frame, text="")
        self.status_label.grid(row=6, column=0, padx=5, pady=5, sticky="w")

    def hypothesis_testing(self):
        self.status_label.config(text="Analiz yapılıyor...", fg="blue")
        self.hypotesis_tests_frame.update_idletasks()

        # Önceki sonuçları temizle
        if hasattr(self, 'result_label') and self.result_label.winfo_exists():
            self.result_label.destroy()

        col1 = self.col1.get()
        col2 = self.col2.get()
        data = self.data

        try:
            if col1 not in data.columns or col2 not in data.columns:
                raise ValueError("Geçersiz sütun seçimi!")

            # Daha iyi kategorik/sayısal algılama
            def is_categorical(series):
                if series.dtype == "object":
                    return True
                # Sadece integer değerler varsa ve benzersiz değer sayısı az ise kategorik
                if series.dtype in ['int64', 'int32'] and len(series.unique()) <= 10:
                    return True
                return False

            col1_type = "kategorik" if is_categorical(data[col1]) else "sayısal"
            col2_type = "kategorik" if is_categorical(data[col2]) else "sayısal"

            result = []
            result.append(f"{col1} sütunu {col1_type} olarak algılandı.")
            result.append(f"{col2} sütunu {col2_type} olarak algılandı.")

            if col1_type == "sayısal" and col2_type == "sayısal":
                # Shapiro-Wilk testi için örneklem boyutu kontrolü
                col1_clean = data[col1].dropna()
                col2_clean = data[col2].dropna()
                
                if len(col1_clean) > 5000 or len(col2_clean) > 5000:
                    # Büyük örneklemler için Kolmogorov-Smirnov testi kullan
                    from scipy.stats import kstest
                    col1_normal = kstest(col1_clean, 'norm')[1] > 0.05
                    col2_normal = kstest(col2_clean, 'norm')[1] > 0.05
                    result.append("Normallik için Kolmogorov-Smirnov testi kullanıldı.")
                else:
                    col1_normal = stats.shapiro(col1_clean)[1] > 0.05
                    col2_normal = stats.shapiro(col2_clean)[1] > 0.05
                    result.append("Normallik için Shapiro-Wilk testi kullanıldı.")

                result.append(f"{col1} sütunu {'normal' if col1_normal else 'normal olmayan'} dağılıma sahip.")
                result.append(f"{col2} sütunu {'normal' if col2_normal else 'normal olmayan'} dağılıma sahip.")

                if col1_normal and col2_normal:
                    test_stat, p_value = stats.pearsonr(col1_clean, col2_clean)
                    result.append("Pearson korelasyon testi uygulandı.")
                else:
                    test_stat, p_value = stats.spearmanr(col1_clean, col2_clean)
                    result.append("Spearman korelasyon testi uygulandı.")

            elif col1_type == "kategorik" and col2_type == "kategorik":
                contingency_table = pd.crosstab(data[col1], data[col2])
                
                # Chi-square testi için yeterli frekans kontrolü
                if (contingency_table < 5).any().any():
                    result.append("Uyarı: Bazı hücreler 5'ten az gözlem içeriyor.")
                
                test_stat, p_value, _, _ = stats.chi2_contingency(contingency_table)
                result.append("Ki-kare testi uygulandı.")

            elif col1_type != col2_type:
                numeric_col = col1 if col1_type == "sayısal" else col2
                category_col = col1 if col1_type == "kategorik" else col2

                unique_categories = data[category_col].dropna().unique()
                if len(unique_categories) == 2:
                    group1 = data[data[category_col] == unique_categories[0]][numeric_col].dropna()
                    group2 = data[data[category_col] == unique_categories[1]][numeric_col].dropna()

                    # Shapiro-Wilk testi için örneklem boyutu kontrolü
                    if len(group1) <= 5000 and len(group2) <= 5000:
                        group1_normal = stats.shapiro(group1)[1] > 0.05
                        group2_normal = stats.shapiro(group2)[1] > 0.05
                    else:
                        from scipy.stats import kstest
                        group1_normal = kstest(group1, 'norm')[1] > 0.05
                        group2_normal = kstest(group2, 'norm')[1] > 0.05

                    if group1_normal and group2_normal:
                        # Varyans homojenliği kontrolü
                        _, levene_p = stats.levene(group1, group2)
                        if levene_p > 0.05:
                            test_stat, p_value = stats.ttest_ind(group1, group2)
                            result.append("Bağımsız t-testi uygulandı.")
                        else:
                            test_stat, p_value = stats.ttest_ind(group1, group2, equal_var=False)
                            result.append("Welch's t-testi uygulandı (eşit olmayan varyanslar).")
                    else:
                        test_stat, p_value = stats.mannwhitneyu(group1, group2, alternative='two-sided')
                        result.append("Mann-Whitney U testi uygulandı.")
                else:
                    groups = [data[data[category_col] == cat][numeric_col].dropna() for cat in unique_categories]
                    
                    # ANOVA varsayımları kontrolü
                    all_normal = True
                    for group in groups:
                        if len(group) <= 5000:
                            if stats.shapiro(group)[1] <= 0.05:
                                all_normal = False
                                break
                        else:
                            from scipy.stats import kstest
                            if kstest(group, 'norm')[1] <= 0.05:
                                all_normal = False
                                break
                    
                    if all_normal:
                        # Varyans homojenliği kontrolü
                        _, levene_p = stats.levene(*groups)
                        if levene_p > 0.05:
                            test_stat, p_value = stats.f_oneway(*groups)
                            result.append("ANOVA testi uygulandı.")
                        else:
                            result.append("Varyans homojenliği sağlanmadığı için Welch's ANOVA önerilir.")
                            test_stat, p_value = stats.f_oneway(*groups)  # Basit ANOVA devam et
                            result.append("ANOVA testi uygulandı (dikkatli yorumlayın).")
                    else:
                        test_stat, p_value = stats.kruskal(*groups)
                        result.append("Kruskal-Wallis testi uygulandı.")
            else:
                raise ValueError("Desteklenmeyen bir veri tipi kombinasyonu.")

            result.append(f"Test istatistiği: {test_stat:.6f}")
            result.append(f"p-değeri: {p_value:.6f}")
            
            alpha = 0.05
            if p_value < alpha:
                result.append(f"Sonuç anlamlı (p < {alpha}): H0 reddedildi.")
            else:
                result.append(f"Sonuç anlamlı değil (p >= {alpha}): H0 reddedilemedi.")

            self.status_label.config(text="Analiz tamamlandı!", fg="green")

            self.result_label = tk.Label(self.hypotesis_tests_frame, text="\n".join(result), 
                                    justify="left", fg="black", wraplength=600)
            self.result_label.grid(row=7, column=0, columnspan=2, padx=5, pady=5, sticky="w")

        except Exception as e:
            self.status_label.config(text="Analiz başarısız!", fg="red")
            messagebox.showerror("Hata", str(e))

    #endregion

    #region DATA VISUALIZATION
    def ask_plot_details(self):

        self.figure = plt.Figure(figsize=(5,5))
        self.canvas = FigureCanvasTkAgg(self.figure, self.root)
        self.canvas.get_tk_widget().grid(row=2, column=1, padx=10, pady=10)
    
        self.plot_details_frame = tk.Frame(self.root)
        self.plot_details_frame.grid(row=2, column=0, padx=10, pady=10, sticky='w')
        
        

        tk.Label(self.plot_details_frame, text="Grafiğin Türü:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
        self.plot_type_var = tk.StringVar(value="Sütun")
        plot_types = ["Sütun","Yatay Bar", "Çizgi", "Box Plot", "Pasta", "Heatmap", "Pairplot", "Jointplot", "Scatter", "Histogram","Violin","Countplot"]
        self.plot_type_menu = tk.OptionMenu(self.plot_details_frame, self.plot_type_var, *plot_types, command=self.update_parameters)
        self.plot_type_menu.grid(row=0, column=1, padx=5, pady=5, sticky='w')

        self.parameters_frame = tk.Frame(self.plot_details_frame)
        self.parameters_frame.grid(row=1, column=0, columnspan=2, padx=5, pady=5, sticky='w')

        plot_button = tk.Button(self.plot_details_frame, text="Grafiği Çiz", command=self.draw_plot, cursor="hand2")
        plot_button.grid(row=2, column=0, columnspan=2, padx=5, pady=10)

        self.update_parameters()

    def update_parameters(self, event=None):
        for widget in self.parameters_frame.winfo_children():
            widget.destroy()

        plot_type = self.plot_type_var.get()

        if plot_type == "Sütun":
            self.add_bar_type_selector()
        elif plot_type == "Yatay Bar":
            self.add_hor_bar_type_selector()
        elif plot_type == "Box Plot":
            self.add_box_plot_type_selector()
        elif plot_type == "Pairplot":
            self.add_pairplot_type_selector()
        elif plot_type == "Jointplot":
            self.add_jointplot_type_selector()
        elif plot_type == "Scatter":
            self.add_scatter_type_selector()
        elif plot_type == "Çizgi":
            self.add_lineplot_type_selector()
        elif plot_type == "Violin":
            self.add_violin_type_selector()
        elif plot_type == "Countplot":
            self.add_countplot_type_selector()
        elif plot_type == "Histogram":
            self.add_histogram_type_selector()
        else:
            self.add_x_column_selector()
            if plot_type in ["Heatmap", "Jointplot"]:
                self.add_y_column_selector()
    
    #region PLOT_PARAMATERS_UPDATE
    
    def add_x_column_selector(self):
        tk.Label(self.parameters_frame, text="X Ekseni:").grid(row=3, column=0, padx=5, pady=5, sticky='w')
        self.x_axis_var = tk.StringVar()
        self.x_axis_menu = tk.OptionMenu(self.parameters_frame, self.x_axis_var, *self.data.columns.tolist())
        self.x_axis_menu.grid(row=3, column=1, padx=5, pady=5, sticky='w')

    def add_y_column_selector(self, optional=False):
        label_text = "Y Ekseni:" if not optional else "Y Ekseni:"
        tk.Label(self.parameters_frame, text=label_text).grid(row=4, column=0, padx=5, pady=5, sticky='w')
        self.y_axis_var = tk.StringVar()
        self.y_axis_menu = tk.OptionMenu(self.parameters_frame, self.y_axis_var, *self.data.columns.tolist())
        self.y_axis_menu.grid(row=4, column=1, padx=5, pady=5, sticky='w')

    def add_hue_selector(self, optional=False):
        label_text = "Hue:" if not optional else "Hue:"
        tk.Label(self.parameters_frame, text=label_text).grid(row=5, column=0, padx=5, pady=5, sticky='w')
        self.hue_var = tk.StringVar()
        self.hue_menu = tk.OptionMenu(self.parameters_frame, self.hue_var, *self.data.columns.tolist())
        self.hue_menu.grid(row=5, column=1, padx=5, pady=5, sticky='w')
    
    def add_histogram_type_selector(self,optimal=False):
        self.add_x_column_selector()
        tk.Label(self.parameters_frame, text="Bins Sayısı:").grid(row=4, column=0, padx=5, pady=5, sticky='w')
        self.bins_var = tk.StringVar(value="30") # Varsayılan değer 30 olsun
        self.bins_spinbox = tk.Spinbox(self.parameters_frame, from_=5, to=100, width=8, textvariable=self.bins_var)
        self.bins_spinbox.grid(row=4, column=1, padx=5, pady=5, sticky='w')
        
    def add_lineplot_type_selector(self):
        tk.Label(self.parameters_frame, text="Çizgi Türü:").grid(row=2, column=0, padx=5, pady=5, sticky='w')
        self.line_type_var = tk.StringVar(value="Huesuz")
        line_types = ["Huesuz", "Huelu"]
        self.line_type_menu = tk.OptionMenu(self.parameters_frame, self.line_type_var, *line_types, command=self.update_line_parameters)
        self.line_type_menu.grid(row=2, column=1, padx=5, pady=5, sticky='w')
        self.update_line_parameters()
    
    def update_line_parameters(self, event=None):
        for widget in self.parameters_frame.winfo_children():
            if isinstance(widget, tk.OptionMenu) and widget != self.line_type_menu:
                widget.destroy()

        line_type = self.line_type_var.get()
        self.add_x_column_selector()
        self.add_y_column_selector()

        if line_type == "Huelu":
            self.add_hue_selector()

    def add_scatter_type_selector(self):
        tk.Label(self.parameters_frame, text="Scatter Türü:").grid(row=2, column=0, padx=5, pady=5, sticky='w')
        self.scatter_type_var = tk.StringVar(value="Huesuz")
        scatter_types = ["Huesuz", "Huelu"]
        self.scatter_type_menu = tk.OptionMenu(self.parameters_frame, self.scatter_type_var, *scatter_types, command=self.update_scatter_parameters)
        self.scatter_type_menu.grid(row=2, column=1, padx=5, pady=5, sticky='w')
        self.update_scatter_parameters()
    
    def update_scatter_parameters(self, event=None):
        for widget in self.parameters_frame.winfo_children():
            if isinstance(widget, tk.OptionMenu) and widget != self.scatter_type_menu:
                widget.destroy()

        scatter_type = self.scatter_type_var.get()
        self.add_x_column_selector()
        self.add_y_column_selector()

        if scatter_type == "Huelu":
            self.add_hue_selector()

    def add_bar_type_selector(self):
        tk.Label(self.parameters_frame, text="Bar Türü:").grid(row=2, column=0, padx=5, pady=5, sticky='w')
        self.bar_type_var = tk.StringVar(value="Tek parametreli")
        bar_types = ["Tek parametreli", "İki parametreli"]
        self.bar_type_menu = tk.OptionMenu(self.parameters_frame, self.bar_type_var, *bar_types, command=self.update_bar_parameters)
        self.bar_type_menu.grid(row=2, column=1, padx=5, pady=5, sticky='w')
        self.update_bar_parameters()
    
    def update_bar_parameters(self, event=None):
        for widget in self.parameters_frame.winfo_children():
            if isinstance(widget, tk.OptionMenu) and widget != self.bar_type_menu:
                widget.destroy()

        bar_type = self.bar_type_var.get()
        self.add_x_column_selector()
        if bar_type == "İki parametreli":
            self.add_y_column_selector()
    
    def add_hor_bar_type_selector(self,event=None):
        tk.Label(self.parameters_frame, text="Yatay Bar Türü:").grid(row=2, column=0, padx=5, pady=5, sticky='w')
        self.hor_bar_type_var = tk.StringVar(value="Tek parametreli")
        hor_bar_types = ["Tek parametreli", "İki parametreli"]
        self.hor_bar_type_menu = tk.OptionMenu(self.parameters_frame, self.bar_type_var, *hor_bar_types, command=self.update_hor_bar_parameters)
        self.hor_bar_type_menu.grid(row=2, column=1, padx=5, pady=5, sticky='w')
        self.update_hor_bar_parameters()
    
    def update_hor_bar_parameters(self,event=None):
        for widget in self.parameters_frame.winfo_children():
            if isinstance(widget, tk.OptionMenu) and widget != self.hor_bar_type_menu:
                widget.destroy()

        hor_bar_type = self.bar_type_var.get()
        self.add_x_column_selector()
        if hor_bar_type == "İki parametreli":
            self.add_y_column_selector()

    def add_box_plot_type_selector(self):
        tk.Label(self.parameters_frame, text="Box Plot Türü:").grid(row=2, column=0, padx=5, pady=5, sticky='w')
        self.box_plot_type_var = tk.StringVar(value="Tek parametreli")
        box_plot_types = ["Tek parametreli", "İki parametreli"]
        self.box_plot_type_menu = tk.OptionMenu(self.parameters_frame, self.box_plot_type_var, *box_plot_types, command=self.update_box_plot_parameters)
        self.box_plot_type_menu.grid(row=2, column=1, padx=5, pady=5, sticky='w')
        self.update_box_plot_parameters()

    def update_box_plot_parameters(self, event=None):
        for widget in self.parameters_frame.winfo_children():
            if isinstance(widget, tk.OptionMenu) and widget != self.box_plot_type_menu:
                widget.destroy()

        box_plot_type = self.box_plot_type_var.get()
        self.add_x_column_selector()
        if box_plot_type == "İki parametreli":
            self.add_y_column_selector()
     
    def add_jointplot_type_selector(self):
        tk.Label(self.parameters_frame,text="JointPlot Türü:").grid(row=2, column=0, padx=5, pady=5, sticky='w')
        self.jointplot_type_var = tk.StringVar(value="hist")
        jointplot_types = ["hist","hex","kde","reg","resid","scatter"]
        self.jointplot_type_menu = tk.OptionMenu(self.parameters_frame,self.jointplot_type_var,*jointplot_types)
        self.jointplot_type_menu.grid(row=2, column=1, padx=5, pady=5, sticky='w')
        self.add_x_column_selector()
        self.add_y_column_selector()

    def add_pairplot_type_selector(self):
        tk.Label(self.parameters_frame, text="Pairplot Türü:").grid(row=2, column=0, padx=5, pady=5, sticky='w')
        self.pairplot_type_var = tk.StringVar(value="Huesuz")
        pairplot_types = ["Huesuz", "Huelu"]
        self.pairplot_type_menu = tk.OptionMenu(self.parameters_frame, self.pairplot_type_var, *pairplot_types, command=self.update_pairplot_parameters)
        self.pairplot_type_menu.grid(row=2, column=1, padx=5, pady=5, sticky='w')
        self.update_pairplot_parameters()

    def update_pairplot_parameters(self, event=None):
        for widget in self.parameters_frame.winfo_children():
            if isinstance(widget, tk.OptionMenu) and widget != self.pairplot_type_menu:
                widget.destroy()

        pairplot_type = self.pairplot_type_var.get()
        if pairplot_type == "Huelu":
            self.add_x_column_selector()
            
    def add_countplot_type_selector(self):
        tk.Label(self.parameters_frame, text="Countplot Türü:").grid(row=2, column=0, padx=5, pady=5, sticky='w')
        self.countplot_type_var = tk.StringVar(value="Huesuz")
        countplot_types = ["Huesuz", "Huelu"]
        self.countplot_type_menu = tk.OptionMenu(self.parameters_frame, self.countplot_type_var, *countplot_types, command=self.update_countplot_parameters)
        self.countplot_type_menu.grid(row=2, column=1, padx=5, pady=5, sticky='w')
        self.update_countplot_parameters()

    def update_countplot_parameters(self, event=None):
        for widget in self.parameters_frame.winfo_children():
            if isinstance(widget, tk.OptionMenu) and widget != self.countplot_type_menu:
                widget.destroy()

        countplot_type = self.countplot_type_var.get()
        self.add_x_column_selector()
        if countplot_type == "Huelu":
            self.add_hue_selector()
    
    def add_violin_type_selector(self):
        tk.Label(self.parameters_frame, text="Violin Plot Türü:").grid(row=2, column=0, padx=5, pady=5, sticky='w')
        self.violin_plot_type_var = tk.StringVar(value="Tek parametreli")
        violin_plot_types = ["Tek parametreli", "İki parametreli Huesuz","İki parametreli Huelu"]
        self.violin_plot_type_menu = tk.OptionMenu(self.parameters_frame, self.violin_plot_type_var, *violin_plot_types, command=self.update_violin_plot_parameters)
        self.violin_plot_type_menu.grid(row=2, column=1, padx=5, pady=5, sticky='w')
        self.update_violin_plot_parameters()
    
    def update_violin_plot_parameters(self,event=None):
        for widget in self.parameters_frame.winfo_children():
            if isinstance(widget, tk.OptionMenu) and widget != self.violin_plot_type_menu:
                widget.destroy()

        violin_plot_type = self.violin_plot_type_var.get()
        self.add_x_column_selector()
        if violin_plot_type == "İki parametreli Huesuz":
            self.add_y_column_selector()
        if violin_plot_type == "İki parametreli Huelu":
            self.add_y_column_selector()
            self.add_hue_selector()

    # endregion
    
    def draw_plot(self):
        
        plot_type = self.plot_type_var.get()

        pairplot_type = self.pairplot_type_var.get() if hasattr(self, 'pairplot_type_var') else None

        if plot_type == "Pairplot" and pairplot_type == "Huesuz":
            self.is_have_x_axis = False
        else:
            self.is_have_x_axis = True

        x_axis_column = None
        if self.is_have_x_axis:
            if self.x_axis_var.get() is None:
                messagebox.showerror("Eksik Girdi", "X Ekseni Giriniz")
                return
            x_axis_column = self.x_axis_var.get()
        

        bar_type = self.bar_type_var.get() if hasattr(self, 'bar_type_var') else None
        hor_bar_type = self.hor_bar_type_var.get() if hasattr(self, 'hor_bar_type_var') else None
        box_plot_type = self.box_plot_type_var.get() if hasattr(self, 'box_plot_type_var') else None
        scatter_plot_type = self.scatter_type_var.get() if hasattr(self,"scatter_type_var") else None
        line_plot_type = self.line_type_var.get() if hasattr(self,"line_type_var") else None
        violin_plot_type = self.violin_plot_type_var.get() if hasattr(self,"violin_plot_type_var") else None
        countplot_type = self.countplot_type_var.get() if hasattr(self,"countplot_type_var") else None
        
        hue_value = None
        if (plot_type == "Scatter" and scatter_plot_type == "Huelu") or (plot_type == "Countplot" and countplot_type == "Huelu") or (plot_type == "Çizgi" and line_plot_type=="Huelu") or ((plot_type == "Violin" and violin_plot_type=="İki parametreli Huelu")):
            hue_value = self.hue_var.get()
        
        
        bins_value = 30 # 
        if plot_type == "Histogram" and hasattr(self, 'bins_var'):
            try:
                # Spinbox'tan gelen değeri integer'a çevir
                bins_value = int(self.bins_var.get())
            except (ValueError):
                bins_value = 30

        if plot_type in ["Histogram", "Pasta","Pairplot","Countplot"]:
            self.is_have_y_axis = False
        elif plot_type == "Sütun" and bar_type == "Tek parametreli":
            self.is_have_y_axis = False
        elif plot_type == "Yatay Bar" and hor_bar_type == "Tek parametreli":
            self.is_have_y_axis = False
        elif plot_type == "Box Plot" and box_plot_type == "Tek parametreli":
            self.is_have_y_axis = False
        elif plot_type == "Violin" and violin_plot_type == "Tek parametreli":
            self.is_have_y_axis = False
        else:
            self.is_have_y_axis = True
        
        y_axis_column = None
        if self.is_have_y_axis:
            if self.y_axis_var.get() is None:
                messagebox.showerror("Eksik Girdi", "Y Ekseni Giriniz")
                return
            y_axis_column = self.y_axis_var.get()

        self.loading_label = tk.Label(self.root, text="Loading...")
        self.loading_label.grid(row=1, column=0, columnspan=2, pady=5)

        def update_plot():
            try:
                self.figure.clear()
                ax = self.figure.add_subplot(111)
                self.plot_graph(ax,x_axis_column, y_axis_column,hue_value, plot_type, bar_type, hor_bar_type, box_plot_type,scatter_plot_type,line_plot_type,violin_plot_type,countplot_type,bins_value)
                self.canvas.draw()
                self.loading_label.destroy()
            except Exception as e:
                self.loading_label.destroy()
                print(e)
                messagebox.showerror("Bir sorun oluştu", f"Bir hata oluştu: Parametreleri Kontrol Ediniz")

        self.root.after(100, update_plot)

        def on_double_click(event):
            new_fig, new_ax = plt.subplots(figsize=(10, 6))
            self.plot_graph(new_ax, x_axis_column, y_axis_column,hue_value, plot_type, bar_type, hor_bar_type, box_plot_type,scatter_plot_type,line_plot_type,violin_plot_type,countplot_type,bins_value)
            if plot_type != "Jointplot": 
                plt.show()

        self.canvas.get_tk_widget().bind("<Double-1>", on_double_click)

    def plot_graph(self, ax, x_axis_column=None, y_axis_column=None,hue_value=None, plot_type=None, bar_type=None, hor_bar_type=None, box_plot_type=None,scatter_plot_type=None,line_plot_type=None,violin_plot_type=None,countplot_type=None,bins_value=None):
        style = "whitegrid"
        if plot_type == "Sütun":
            if bar_type == "Tek parametreli":
                self.data[x_axis_column].value_counts().plot(kind='bar', ax=ax)
                ax.set_xlabel(x_axis_column)
                ax.set_ylabel("Value Count")
                ax.set_title(f"{x_axis_column} Value Count Sütun Grafiği")
            else:
                plot_data = self.data.groupby([x_axis_column, y_axis_column]).size().unstack()
                plot_data.plot(kind="bar", stacked=False, ax=ax)
                ax.set_xlabel(x_axis_column)
                ax.set_ylabel(y_axis_column)
                ax.set_title(f"{x_axis_column}-{y_axis_column} Sütun Grafiği")
        elif plot_type == "Yatay Bar":
            if hor_bar_type == "Tek parametreli":
                data_count = self.data[x_axis_column].value_counts()
                sns.set_style(style)
                sns.barplot(y=data_count.index, x=data_count.values,orient="h", ax=ax)
                ax.set_title(f'{x_axis_column} distribution')
                ax.set_xlabel('no')
                ax.set_ylabel(f'{x_axis_column}')
            else:
                data_worth = self.data.groupby(x_axis_column)[y_axis_column].mean().sort_values()
                sns.set_style(style)
                sns.barplot(y=data_worth.index, x=data_worth.values,orient="h", ax=ax)
                ax.set_title(f'Average {y_axis_column} by {x_axis_column}')
                ax.set_xlabel(f'Average {y_axis_column}')
                ax.set_ylabel(f'{x_axis_column}')
        elif plot_type == "Çizgi":
            # grouped_data = self.data.groupby(x_axis_column)[y_axis_column].sum()
            # result = pd.DataFrame({y_axis_column: grouped_data})
            if line_plot_type == "Huesuz":
                sns.set_style(style)
                sns.lineplot(data=self.data,x=x_axis_column,y=y_axis_column,ax=ax)
                ax.set_xlabel(x_axis_column)
                ax.set_ylabel(y_axis_column)
                ax.set_title(f" {x_axis_column}-{y_axis_column}  Çizgi Grafiği")
            else:
                sns.set_style(style)
                sns.lineplot(data=self.data,x=x_axis_column,y=y_axis_column,hue=hue_value,ax=ax)
                ax.set_xlabel(x_axis_column)
                ax.set_ylabel(y_axis_column)
                ax.set_title(f" {x_axis_column}-{y_axis_column}  Çizgi Grafiği with hue {hue_value}")
        elif plot_type == "Box Plot":
            if box_plot_type == "Tek parametreli":
                sns.set_style(style)
                sns.boxplot(x=self.data[x_axis_column], ax=ax, orient='h')
                ax.set_title(f"{x_axis_column} Box Plot")
            else:
                sns.set_style(style)
                sns.boxplot(x=x_axis_column, y=y_axis_column, data=self.data, ax=ax, orient='h')
                ax.set_title(f"{x_axis_column}-{y_axis_column} Box Plot")
        elif plot_type == "Violin":
            if violin_plot_type == "Tek parametreli":
                sns.set_style(style)
                sns.violinplot(y=self.data[x_axis_column],ax=ax)
                ax.set_title(f"{x_axis_column} Violin Plot")
            elif violin_plot_type == "İki parametreli Huesuz":
                sns.set_style(style)
                sns.violinplot(data=self.data, x=x_axis_column, y=y_axis_column,ax=ax)
                ax.set_title(f"{x_axis_column}-{y_axis_column} Violin Plot")
            else:
                sns.set_style(style)
                sns.violinplot(data=self.data, x=x_axis_column, y=y_axis_column,hue=hue_value,ax=ax)
                ax.set_title(f"{x_axis_column}-{y_axis_column} Violin Plot with Hue {hue_value}")
        elif plot_type == "Heatmap":
            pivot_table = self.data.pivot_table(index=y_axis_column, columns=x_axis_column, aggfunc='size', fill_value=0)
            sns.set_style(style)
            sns.heatmap(pivot_table, annot=True, cmap="YlGnBu", fmt='d', ax=ax)
            ax.set_title(f"{x_axis_column}-{y_axis_column} Heatmap")
        elif plot_type == "Pasta":
                self.data[x_axis_column].value_counts().plot.pie(ax=ax, autopct='%1.1f%%')
                ax.set_ylabel(x_axis_column)
                ax.set_title("Pasta Grafiği")
        elif plot_type == "Pairplot":
            if self.pairplot_type_var.get() == "Huelu":
                sns.set_style(style)
                sns.pairplot(self.data, hue=x_axis_column)
                ax.set_title(f" Pairplot with Hue {x_axis_column}")
                plt.show()
            else:
                sns.set_style(style)
                sns.pairplot(self.data)
                ax.set_title(f"Pairplot")
                plt.show()
        elif plot_type == "Jointplot":
            kind = self.jointplot_type_var.get()
            sns.set_style(style)
            sns.jointplot(x=x_axis_column, y=y_axis_column, data=self.data,kind=kind)
            ax.set_title("Jointplot")
            plt.show()
        elif plot_type == "Scatter":
            if scatter_plot_type == "Huesuz":
                sns.set_style(style)
                sns.scatterplot(data=self.data, x=x_axis_column, y=y_axis_column, ax=ax)
                ax.set_xlabel(x_axis_column)
                ax.set_ylabel(y_axis_column)
                ax.set_title(f"{x_axis_column}-{y_axis_column} Scatter Grafiği")
            else:
                sns.set_style(style)
                sns.scatterplot(data=self.data, x=x_axis_column, y=y_axis_column, hue=hue_value, ax=ax)
                ax.set_xlabel(x_axis_column)
                ax.set_ylabel(y_axis_column)
                ax.set_title(f"{x_axis_column}-{y_axis_column} Scatter Grafiği with Hue {hue_value}")
        elif plot_type == "Countplot":
            if countplot_type == "Huesuz":
                sns.set_style(style)
                sns.countplot(y=x_axis_column,data=self.data,ax=ax)
                ax.set_title(f"{x_axis_column} Countplot Grafiği")
            else:
                sns.set_style(style)
                sns.countplot(data=self.data, y=x_axis_column,hue=hue_value, ax=ax)
                ax.set_title(f"{x_axis_column} Countplot Grafiği with Hue {hue_value}")
        elif plot_type == "Histogram":
            sorted_data = self.data[x_axis_column].sort_values()
            sns.set_style(style)
            sns.histplot(sorted_data, kde=True, bins=bins_value, ax=ax)
            ax.set_xlabel(x_axis_column)
            ax.set_ylabel("Frekans")
            ax.set_title(f"{x_axis_column} Histogram")
    #endregion

    #region MODEL TRAINING
    def ask_model_details(self):
        # Adım 1: Canvas ve Scrollbar'ı tutacak bir dış çerçeve oluşturun.
        self.container = tk.Frame(self.root)
        self.container.grid(row=3, column=0,columnspan=2,rowspan=4, padx=10, pady=10, sticky='nsew')
        self.container.grid_rowconfigure(0, weight=1)
        self.container.grid_columnconfigure(0, weight=1)

        # Adım 2: Canvas ve Scrollbar'ı bu dış çerçevenin içine oluşturun.
        canvas = tk.Canvas(self.container, borderwidth=0, highlightthickness=0)
        v_scrollbar = ttk.Scrollbar(self.container, orient="vertical", command=canvas.yview)
        
        # Adım 3: Kaydırılacak olan asıl içeriği tutacak çerçeveyi Canvas'ın içine oluşturun.
        self.model_details_frame = tk.Frame(canvas)

        # Adım 4: Scrollbar ve Canvas'ı birbirine bağlayın.
        canvas.configure(yscrollcommand=v_scrollbar.set)
        canvas.grid(row=0, column=0, sticky='nsew')
        v_scrollbar.grid(row=0, column=1, sticky='ns')

        # Adım 5: İçerik çerçevesini Canvas'ın içine yerleştirin.
        frame_id = canvas.create_window((0, 0), window=self.model_details_frame, anchor="nw")

        # Adım 6: Dinamik boyutlandırma için olayları (events) bağlayın.
        def on_frame_configure(event):
            # İçerik çerçevesi (frame) büyüdüğünde kaydırma bölgesini güncelleyin.
            canvas.configure(scrollregion=canvas.bbox("all"))

        def on_canvas_configure(event):
            # Canvas'ın genişliği değiştiğinde içerik çerçevesinin genişliğini de güncelleyin.
            canvas.itemconfig(frame_id, width=event.width)

        self.model_details_frame.bind("<Configure>", on_frame_configure)
        canvas.bind("<Configure>", on_canvas_configure)

        # --- İçeriğiniz artık buraya eklenir ---
        # (Bu kısım aynı kalır)
        tk.Label(self.model_details_frame, text="İşlem Tipi:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
        
        self.proccess_category_var = tk.StringVar(value="Reg")
        procces_types = ["Reg", "Class", "Clust"]
        self.proccess_category_menu = ttk.Combobox(self.model_details_frame, 
                                                textvariable=self.proccess_category_var, 
                                                values=procces_types, 
                                                cursor="hand2")
        self.proccess_category_menu.grid(row=0, column=1, padx=5, pady=5, sticky='w')

        tk.Button(self.model_details_frame, 
                text="İşlem Seç", 
                command=self.update_model_types, 
                cursor="hand2").grid(row=0, column=2, padx=5, pady=5, sticky='w')
    
    def define_hyperparameter_map(self):
        self.hyperparameter_map = {
            # --- Classification Models ---
            "Decision Tree Classifier": {
                'criterion': {'type': 'checklist', 'options': ['gini', 'entropy', 'log_loss']},
                'splitter': {'type': 'checklist', 'options': ['best', 'random']},
                'max_depth': {'type': 'entry', 'default': '5, 10, 15, None'},
                'min_samples_split': {'type': 'entry', 'default': '2, 5, 10'},
                'max_features': {'type': 'checklist', 'options': ['sqrt', 'log2', None]}
            },
            "Random Forest Classifier": {
                'n_estimators': {'type': 'entry', 'default': '100, 200, 300'},
                'criterion': {'type': 'checklist', 'options': ['gini', 'entropy', 'log_loss']},
                'max_depth': {'type': 'entry', 'default': '10, 20, 30, None'},
                'min_samples_split': {'type': 'entry', 'default': '2, 5, 10'},
                'max_features': {'type': 'checklist', 'options': ['sqrt', 'log2', None]}
            },
            "SVC": {
                'C': {'type': 'entry', 'default': '0.1, 1, 10'},
                'kernel': {'type': 'checklist', 'options': ['linear', 'poly', 'rbf', 'sigmoid']},
                'gamma': {'type': 'checklist', 'options': ['scale', 'auto']},
                'degree': {'type': 'entry', 'default': '2, 3, 4'} # Only for 'poly' kernel
            },
            "KNN Classifier": {
                'n_neighbors': {'type': 'entry', 'default': '3, 5, 7, 9'},
                'metric': {'type': 'checklist', 'options': ['euclidean', 'manhattan', 'minkowski', 'cosine']},
                'weights': {'type': 'checklist', 'options': ['uniform', 'distance']},
                'algorithm': {'type': 'checklist', 'options': ['auto', 'ball_tree', 'kd_tree', 'brute']}
            },
            
            # --- Regression Models ---
            "SVR": {
                'C': {'type': 'entry', 'default': '0.1, 1, 10, 100'},
                'kernel': {'type': 'checklist', 'options': ['linear', 'poly', 'rbf', 'sigmoid']},
                'gamma': {'type': 'checklist', 'options': ['scale', 'auto']},
                'degree': {'type': 'entry', 'default': '2, 3'} # Only effective for 'poly' kernel
            },
            "Ridge": {
                'alpha': {'type': 'entry', 'default': '0.01, 0.1, 1, 10, 100'},
                'solver': {'type': 'checklist', 'options': ['auto', 'svd', 'cholesky', 'lsqr', 'sag']}
            },
            "Lasso": {
                'alpha': {'type': 'entry', 'default': '0.01, 0.1, 1, 10'}
            },
            "ElasticNet": {
                'alpha': {'type': 'entry', 'default': '0.01, 0.1, 1, 10'},
                'l1_ratio': {'type': 'entry', 'default': '0.1, 0.5, 0.9'}
            },
            "Decision Tree Regressor": {
                'criterion': {'type': 'checklist', 'options': ['squared_error', 'friedman_mse', 'absolute_error']},
                'splitter': {'type': 'checklist', 'options': ['best', 'random']},
                'max_depth': {'type': 'entry', 'default': '5, 10, 15, None'},
                'min_samples_split': {'type': 'entry', 'default': '2, 5, 10'},
                'max_features': {'type': 'checklist', 'options': ['sqrt', 'log2', None]}
            },
            "Random Forest Regressor": {
                'n_estimators': {'type': 'entry', 'default': '100, 200'},
                'criterion': {'type': 'checklist', 'options': ['squared_error', 'absolute_error']},
                'max_depth': {'type': 'entry', 'default': '10, 20, None'},
                'min_samples_split': {'type': 'entry', 'default': '2, 5'}
            }
        }
    
    def update_model_types(self,event=None):
        model_types_dict = {"Reg":["Lineer Regresyon","Polinomal Regresyon","Ridge", "RidgeCV", "Lasso", "LassoCV", "ElasticNet", "ElasticNetCV","SVR","Decision Tree Regressor","Random Forest Regressor","TabPFN Regressor"],
                            "Class":["Lojistik Regresyon","KNN Classifier","SVC","Naive Bayes Classifier","Decision Tree Classifier","Random Forest Classifier","XGB Classifier","CATBOOST Classifier","Gradiant Boost Classifier","TabPFN Classifier"],
                            "Clust":["KMEAN Cluster","Agglomerative Cluster","DBSCAN","Dendrogram"]} 
        selected_proccess_type = self.proccess_category_var.get()

        tk.Label(self.model_details_frame, text="Model Tipi:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
        self.model_category_var = tk.StringVar(value=model_types_dict[selected_proccess_type][0])
        model_types = model_types_dict[selected_proccess_type]
        self.model_category_menu= ttk.Combobox(self.model_details_frame, textvariable=self.model_category_var,values=model_types, cursor="hand2")
        self.model_category_menu.grid(row=0, column=1, padx=5, pady=5, sticky='w')
        tk.Button(self.model_details_frame,text="Model Seç",command=self.update_model_options,cursor="hand2").grid(row=0, column=2, padx=5, pady=5, sticky='w')

        tk.Label(self.model_details_frame, text="X Columns:").grid(row=1, column=0, padx=5, pady=5, sticky='w')
        self.x_columns_listbox = tk.Listbox(self.model_details_frame, selectmode=tk.MULTIPLE, height=4)
        self.x_columns_listbox.grid(row=1, column=1, padx=5, pady=5, sticky='w')
        self.columns_list = []
        list=[]
        for col in self.data.columns:
            list.append(col)
            self.columns_list.append(col)
            self.x_columns_listbox.insert(tk.END, col)
        tk.Button(self.model_details_frame,text="X Ayarla",command=self.select_x,cursor="hand2").grid(row=1, column=2, padx=5, pady=5, sticky='w')

        self.y_column_label = tk.Label(self.model_details_frame, text="Y Column:")
        self.y_column_label.grid(row=2, column=0, padx=5, pady=5, sticky='w')
        self.y_column_var = tk.StringVar(value="")
        self.y_column_menu = ttk.Combobox(self.model_details_frame, textvariable=self.y_column_var, values=list, state="readonly")
        self.y_column_menu.grid(row=2, column=1, padx=5, pady=5, sticky='w')

        self.additional_options_frame = tk.Frame(self.model_details_frame)
        self.additional_options_frame.grid(row=3, column=0, columnspan=2, padx=5, pady=5, sticky='w')
        self.additional_options_frame.grid_remove()
        
        self.validation_type_var = tk.StringVar(value="Outofsample")
        
        self.validation_frame = tk.LabelFrame(self.model_details_frame, text="Validation Yöntemi")
        self.validation_frame.grid(row=4, column=0, columnspan=3, padx=5, pady=5, sticky='ew')

        tk.Radiobutton(self.validation_frame, text="Out-of-Sample", variable=self.validation_type_var, value="Outofsample", command=self.update_validation_options, cursor="hand2").pack(side=tk.LEFT, padx=5)
        tk.Radiobutton(self.validation_frame, text="Cross-Validation", variable=self.validation_type_var, value="CrossValidation", command=self.update_validation_options, cursor="hand2").pack(side=tk.LEFT, padx=5)
        
        self.test_size_label = tk.Label(self.model_details_frame, text="Test Yüzdesi (%):")
        self.test_size_entry = tk.Entry(self.model_details_frame)

        self.cv_folds_label = tk.Label(self.model_details_frame, text="CV Folds:")
        self.cv_folds_entry = tk.Entry(self.model_details_frame)
        
        self.test_size_label = tk.Label(self.model_details_frame, text="Test Yüzdesi:")
        self.test_size_label.grid(row=5, column=0, padx=5, pady=5, sticky='w')
        self.test_size = tk.Entry(self.model_details_frame)
        self.test_size.grid(row=5, column=1, padx=5, pady=5, sticky='w')
        
        tk.Button(self.model_details_frame,text="Fit",command=self.model_fit,cursor="hand2").grid(row=6, column=0, padx=5, pady=5, sticky='w')
    
    def update_validation_options(self):
        selected_option = self.validation_type_var.get()

        self.test_size_label.grid_remove()
        self.test_size_entry.grid_remove()
        self.cv_folds_label.grid_remove()
        self.cv_folds_entry.grid_remove()

        if selected_option == "Outofsample":
            self.test_size_label.grid(row=5, column=0, padx=5, pady=5, sticky='w')
            self.test_size_entry.grid(row=5, column=1, padx=5, pady=5, sticky='w')
            self.test_size_entry.delete(0, tk.END)
            self.test_size_entry.insert(0, "20") 
        elif selected_option == "CrossValidation":
            self.cv_folds_label.grid(row=5, column=0, padx=5, pady=5, sticky='w')
            self.cv_folds_entry.grid(row=5, column=1, padx=5, pady=5, sticky='w')
            self.cv_folds_entry.delete(0, tk.END)
            self.cv_folds_entry.insert(0, "5")
    
    def toggle_manual_input_for_cluster(self):
        if self.selection_var.get() == "manual":
            self.n_clusters_label.grid(row=2, column=0, padx=5, pady=5, sticky='w')
            self.n_clusters_entry.grid(row=2, column=1, padx=5, pady=5, sticky='w')
        else:
            self.n_clusters_label.grid_forget()
            self.n_clusters_entry.grid_forget()
    
    def update_model_options(self, event=None):
        # This function is now simplified. It sets up the choice between manual and tuning modes.
        selected_model = self.model_category_var.get()
        
        # Clear previous widgets
        for widget in self.additional_options_frame.winfo_children():
            widget.destroy()

        # Re-enable widgets that might be hidden by clustering models
        self.y_column_label.grid()
        self.y_column_menu.grid()
        self.validation_frame.grid()
        self.update_validation_options() # Call this to show the correct validation entry

        # Handle clustering models separately as they don't use the tuning framework
        if selected_model in ["KMEAN Cluster", "Agglomerative Cluster", "DBSCAN", "Dendrogram"]:
            self.build_manual_ui(selected_model) # Use the manual builder
        else:
            # Create a frame for the mode selection (Manual vs. Tuning)
            mode_frame = tk.Frame(self.additional_options_frame)
            mode_frame.pack(pady=5, anchor='w')

            self.param_mode_var = tk.StringVar(value="manual")
            
            tk.Radiobutton(mode_frame, text="Manual Input", variable=self.param_mode_var, 
                           value="manual", command=self.toggle_parameter_mode).pack(side=tk.LEFT)
            tk.Radiobutton(mode_frame, text="Hyperparameter Tuning", variable=self.param_mode_var, 
                           value="tuning", command=self.toggle_parameter_mode).pack(side=tk.LEFT)

            # This frame will hold either the manual widgets or the tuning widgets
            self.param_entry_frame = tk.Frame(self.additional_options_frame)
            self.param_entry_frame.pack(fill=tk.BOTH, expand=True)

            self.toggle_parameter_mode() # Initial call to build the UI

        self.additional_options_frame.grid()
    
    def toggle_parameter_mode(self):
        """
        "Manuel Giriş" ve "Hiperparametre Ayarlama" radyo butonlarına tıklandığında,
        ilgili arayüzü oluşturmak için doğru fonksiyonu çağırır.
        """
        for widget in self.param_entry_frame.winfo_children():
            widget.destroy()
            
        selected_model = self.model_category_var.get()
        mode = self.param_mode_var.get()

        if mode == "manual":
            self.build_manual_ui(selected_model)
        elif mode == "tuning":
            self.build_hyperparameter_ui(selected_model)
    
    def build_manual_ui(self, selected_model):
        """
        Seçilen model için manuel parametre giriş arayüzünü oluşturur.
        """
        frame = self.param_entry_frame
        self.kernels = ["linear","poly","rbf","sigmoid","precomputed"]

        if selected_model == "Polinomal Regresyon":
            tk.Label(frame, text="Derece:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
            self.degree = tk.Entry(frame)
            self.degree.grid(row=0, column=1, padx=5, pady=5, sticky='w')
        elif selected_model in ["Ridge", "Lasso"]:
            tk.Label(frame, text="Alpha:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
            self.alpha_entry = tk.Entry(frame, width=10)
            self.alpha_entry.grid(row=0, column=1, padx=5, pady=5, sticky='w')
            self.alpha_entry.insert(0, "1.0")
        elif selected_model == "ElasticNet":
            tk.Label(frame, text="Alpha:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
            self.alpha_entry = tk.Entry(frame, width=10)
            self.alpha_entry.grid(row=0, column=1, padx=5, pady=5, sticky='w')
            self.alpha_entry.insert(0, "1.0")
            tk.Label(frame, text="L1 Ratio:").grid(row=1, column=0, padx=5, pady=5, sticky='w')
            self.l1_ratio_entry = tk.Entry(frame, width=10)
            self.l1_ratio_entry.grid(row=1, column=1, padx=5, pady=5, sticky='w')
            self.l1_ratio_entry.insert(0, "0.5")
        elif selected_model == "KNN Classifier":
            tk.Label(frame, text="Komşu Sayısı (k):").grid(row=0, column=0, padx=5, pady=5, sticky='w')
            self.k = tk.Entry(frame)
            self.k.grid(row=0, column=1, padx=5, pady=5, sticky='w')
            tk.Label(frame, text="Uzaklık Ölçümü:").grid(row=1, column=0, padx=5, pady=5, sticky='w')
            self.knn_metric = ttk.Combobox(frame, values=["euclidean", "manhattan", "minkowski", "cosine"], state="readonly", cursor="hand2")
            self.knn_metric.set("minkowski") # sklearn varsayılan değeri
            self.knn_metric.grid(row=1, column=1, padx=5, pady=5, sticky='w')
            self.apply_elbow_var = tk.BooleanVar(value=False)
            tk.Checkbutton(frame, text="Elbow Yöntemi ile Optimum k Seçimi", variable=self.apply_elbow_var, cursor="hand2").grid(row=2, column=0, columnspan=2, padx=5, pady=5, sticky='w')
        elif selected_model in ["SVR", "SVC"]:
            tk.Label(frame, text="Kernel:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
            self.kernel = ttk.Combobox(frame, textvariable="linear", values=self.kernels, cursor="hand2")
            self.kernel.grid(row=0, column=1, padx=5, pady=5, sticky='w')
        elif selected_model in ["Random Forest Regressor", "Random Forest Classifier"]:
            tk.Label(frame, text="N-Estimator:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
            self.n_estimator = tk.Entry(frame)
            self.n_estimator.grid(row=0, column=1, padx=5, pady=5, sticky='w')
        elif selected_model == "CATBOOST Classifier":
            tk.Label(frame, text="Iterations:").grid(row=0, column=0, padx=5, pady=5, sticky='w')
            self.iterations = tk.Entry(frame)
            self.iterations.grid(row=0, column=1, padx=5, pady=5, sticky='w')
            tk.Label(frame, text="Learning Rate:").grid(row=1, column=0, padx=5, pady=5, sticky='w')
            self.lr = tk.Entry(frame)
            self.lr.grid(row=1, column=1, padx=5, pady=5, sticky='w')
            tk.Label(frame, text="Depth:").grid(row=2, column=0, padx=5, pady=5, sticky='w')
            self.depth = tk.Entry(frame)
            self.depth.grid(row=2, column=1, padx=5, pady=5, sticky='w')
        elif selected_model == "KMEAN Cluster" or selected_model == "Agglomerative Cluster":
            self.y_column_label.grid_remove()
            self.validation_frame.grid_remove()
            self.y_column_menu.grid_remove()
            self.test_size_label.grid_remove()
            self.test_size_entry.grid_remove()
            self.cv_folds_label.grid_remove()
            self.cv_folds_entry.grid_remove()
            self.selection_var = tk.StringVar(value="automatic")
            self.auto_radio = tk.Radiobutton(frame, text="Otomatik", variable=self.selection_var, value="automatic", command=self.toggle_manual_input_for_cluster)
            self.auto_radio.grid(row=0, column=0, padx=5, pady=5, sticky='w')
            self.manual_radio = tk.Radiobutton(frame, text="Manuel", variable=self.selection_var, value="manual", command=self.toggle_manual_input_for_cluster)
            self.manual_radio.grid(row=1, column=0, padx=5, pady=5, sticky='w')
            self.n_clusters_label = tk.Label(frame, text="Cluster Sayısı:")
            self.n_clusters_entry = tk.Entry(frame)
            self.toggle_manual_input_for_cluster()
        elif selected_model == "DBSCAN":
            self.y_column_label.grid_remove()
            self.validation_frame.grid_remove()
            self.y_column_menu.grid_remove()
            self.test_size_label.grid_remove()
            self.test_size_entry.grid_remove()
            self.cv_folds_label.grid_remove()
            self.cv_folds_entry.grid_remove()
            self.eps_label = tk.Label(frame, text="Eps (Epsilon):")
            self.eps_label.grid(row=0, column=0, padx=5, pady=5, sticky='w')
            self.eps = tk.Entry(frame)
            self.eps.grid(row=0, column=1, padx=5, pady=5, sticky='w')
            self.min_samples_label = tk.Label(frame, text="Min Samples:")
            self.min_samples_label.grid(row=1, column=0, padx=5, pady=5, sticky='w')
            self.min_samples = tk.Entry(frame)
            self.min_samples.grid(row=1, column=1, padx=5, pady=5, sticky='w')
        elif selected_model == "Dendrogram":
            self.y_column_label.grid_remove()
            self.validation_frame.grid_remove()
            self.y_column_menu.grid_remove()
            self.test_size_label.grid_remove()
            self.test_size_entry.grid_remove()
            self.cv_folds_label.grid_remove()
            self.cv_folds_entry.grid_remove()
    
    def build_hyperparameter_ui(self, selected_model):
        """
        Seçilen model için hiperparametre ayarlama arayüzünü dinamik olarak oluşturur.
        """
        frame = self.param_entry_frame
        self.hyperparameter_widgets = {}

        tk.Label(frame, text="Ayarlama Yöntemi:", font=('Helvetica', 10, 'bold')).grid(row=0, column=0, padx=5, pady=5, sticky='w')
        self.tuning_method_var = tk.StringVar(value="GridSearchCV")
        tuning_methods = ["GridSearchCV", "RandomizedSearchCV"]
        method_menu = ttk.Combobox(frame, textvariable=self.tuning_method_var, values=tuning_methods, state="readonly")
        method_menu.grid(row=0, column=1, padx=5, pady=5, sticky='w')
        
        self.plot_all_tuning_var = tk.BooleanVar(value=False)
        tk.Checkbutton(frame, text="Tüm Kombinasyonların Başarı Grafiğini Çiz", variable=self.plot_all_tuning_var, cursor="hand2").grid(row=0, column=2, padx=5, pady=5, sticky='w')
        
        params = self.hyperparameter_map.get(selected_model)
        if not params:
            tk.Label(frame, text="Bu model için önceden tanımlanmış hiperparametre bulunmuyor.", fg="red").grid(row=1, column=0, columnspan=2)
            return

        tk.Label(frame, text="Parametreler:", font=('Helvetica', 10, 'bold')).grid(row=1, column=0, padx=5, pady=10, sticky='w')
        
        current_row = 2
        for param, config in params.items():
            tk.Label(frame, text=f"{param}:").grid(row=current_row, column=0, padx=5, pady=2, sticky='w')
            
            if config['type'] == 'entry':
                widget = tk.Entry(frame, width=30)
                widget.insert(0, config.get('default', ''))
                widget.grid(row=current_row, column=1, padx=5, pady=2, sticky='w')
                tk.Label(frame, text="(virgülle ayırın)", fg='grey').grid(row=current_row, column=2, padx=5, sticky='w')
                self.hyperparameter_widgets[param] = {'widget': widget, 'type': 'entry'}
            elif config['type'] == 'checklist':
                list_frame = tk.Frame(frame)
                list_frame.grid(row=current_row, column=1, padx=5, pady=2, sticky='w')
                widget = tk.Listbox(list_frame, selectmode=tk.MULTIPLE, height=min(len(config['options']), 4), exportselection=False)
                for option in config['options']:
                    widget.insert(tk.END, str(option))
                widget.pack(side=tk.LEFT)
                
                scrollbar = tk.Scrollbar(list_frame, orient='vertical', command=widget.yview)
                scrollbar.pack(side=tk.RIGHT, fill='y')
                widget.config(yscrollcommand=scrollbar.set)
                
                self.hyperparameter_widgets[param] = {'widget': widget, 'type': 'checklist'}
            
            current_row += 1
    
    def select_x(self):
        self.selected_x_indices = self.x_columns_listbox.curselection()
        self.selected_x_columns = [self.columns_list[i] for i in self.selected_x_indices]
    
    def plot_and_find_elbow(self, X, y, k_values, metric):
        k_values = sorted(k_values)
        error_rates = []
        
        xtrain, xtest, ytrain, ytest = train_test_split(X, y, test_size=0.25, random_state=114)
        for k in k_values:
            knn = KNeighborsClassifier(n_neighbors=k, metric=metric)
            knn.fit(xtrain, ytrain)
            pred_i = knn.predict(xtest)
            error_rates.append(np.mean(pred_i != ytest))
            
        best_index = np.argmin(error_rates)
        best_k = k_values[best_index]
        
        plt.figure(figsize=(10, 6))
        plt.plot(k_values, error_rates, color='royalblue', linestyle='dashed', marker='o', markerfacecolor='orange', markersize=8)
        
        plt.scatter(best_k, error_rates[best_index], color='red', s=200, zorder=5, label=f'Optimum k Noktası (k={best_k})')
        
        plt.title(f'KNN Hata Oranı vs. k Değeri (Metrik: {metric})')
        plt.xlabel('k Değeri')
        plt.ylabel('Ortalama Hata Oranı')
        plt.xticks(k_values)
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.show()
        
        return best_k
    
    def model_fit(self): 
        try:
            isCluster = False
            scaler = StandardScaler()
            model_type = self.model_category_menu.get()
            self.status_label = tk.Label(self.model_details_frame,text="Eğitim Başlıyor ...")
            self.status_label.grid(row=7,column=0,padx=5,pady=5,sticky="w")
            if self.selected_x_columns is None:
                messagebox.showerror("Eksik Değer","x değerlerini girmelisiniz")
                return
            x_df = self.data[self.selected_x_columns]
            x_df = pd.get_dummies(x_df)
            self.feature_names = x_df.columns.to_list()

            metrics = ""
            self.cluster_list = ["Agglomerative Cluster","KMEAN Cluster","Dendrogram","DBSCAN"]
            
            
            if model_type in self.cluster_list:
                isCluster = True
                if model_type == "KMEAN Cluster":    
                    if self.selection_var.get() == "automatic":
                        wcss = []
                        max_clusters = 10
                        for k in range(1, max_clusters + 1):
                            kmeans = KMeans(n_clusters=k, init="k-means++", random_state=114)
                            kmeans.fit(x_df)
                            wcss.append(kmeans.inertia_)
                        
                        diff = np.diff(wcss)
                        diff2 = np.diff(diff)
                        n_clusters = np.argmin(diff2) + 2  
                    
                    else:
                        try:
                            n_clusters = int(self.n_clusters_entry.get())
                            if n_clusters < 1:
                                raise ValueError("Cluster sayısı 0'dan büyük olmalıdır.")
                        except ValueError as e:
                            print(f"Hata: {e}")
                            return

                    self.model = KMeans(n_clusters=n_clusters, init="k-means++", random_state=114)
                    y_pred = self.model.fit_predict(x_df)

                    self.plot_cluster("KMEAN Cluster", x_df, y_pred)
                elif model_type == "Agglomerative Cluster":
                    isCluster = True
                    
                    if self.selection_var.get() == "automatic":
                        wcss = [] 
                        max_clusters = 10
                        for k in range(1, max_clusters + 1):
                            model = AgglomerativeClustering(n_clusters=k, metric="euclidean", linkage="ward")
                            model.fit(x_df)
                            centers = [x_df[model.labels_ == i].mean(axis=0) for i in range(k)]
                            distances = pairwise_distances_argmin_min(x_df, centers)[1]
                            distortion = sum(distances**2)
                            wcss.append(distortion)
                        
                        diff = np.diff(wcss)
                        diff2 = np.diff(diff)
                        n_clusters = np.argmin(diff2) + 2  # +2 çünkü diff2, diff'in bir eleman eksik olacak şekilde hesaplanır
                        
                    else:
                        try:
                            n_clusters = int(self.n_clusters_entry.get())
                            if n_clusters < 1:
                                raise ValueError("Cluster sayısı 0'dan büyük olmalıdır.")
                        except ValueError as e:
                            print(f"Hata: {e}")
                            return

                    self.model = AgglomerativeClustering(n_clusters=n_clusters, metric="euclidean", linkage="ward")
                    y_pred = self.model.fit_predict(x_df)

                    self.plot_cluster("Agglomerative Cluster", x_df, y_pred)
                elif model_type == "DBSCAN":
                    isCluster = True
                    if not self.eps.get():
                        messagebox.showerror("Eksik Değer","eps değerlerini girmelisiniz")
                        return
                    if not self.min_samples.get():
                        messagebox.showerror("Eksik Değer","min_samples değerlerini girmelisiniz")
                        return
                    eps = float(self.eps.get())
                    min_samples = int(self.min_samples.get())
                    dbscan = DBSCAN(eps=eps,min_samples=min_samples)
                    y_pred = dbscan.fit_predict(x_df)
                    self.plot_cluster("DBSCAN Kümeleme Sonuçları", x_df, y_pred)         
                elif model_type == "Dendrogram":
                    isCluster = True
                    dendrogram = sch.dendrogram(sch.linkage(x_df,method="ward"))
                    plt.show()
            else:
                if self.y_column_menu.get() is None:
                    messagebox.showerror("Eksik Değer","y değerini girmelisiniz")
                    return
                selected_y_column = self.y_column_menu.get()
                y_df = self.data[selected_y_column]
                self.y_df_classes = y_df.unique()
                if y_df.dtype == 'object':
                    label_encoder = LabelEncoder()
                    y_df = label_encoder.fit_transform(y_df)

                param_mode = self.param_mode_var.get()

                if param_mode == "tuning":
                    metrics = self.perform_hyperparameter_tuning(x_df, y_df, model_type)
                else: # Manuel Mod
                    self.model = None
                    if model_type == "Lineer Regresyon": self.model = LinearRegression()
                    elif model_type == "Polinomal Regresyon":
                        poly_features = PolynomialFeatures(degree=int(self.degree.get()))
                        x_df_scaled = poly_features.fit_transform(x_df_scaled)
                        self.model = LinearRegression()
                    elif model_type == "Ridge": self.model = Ridge(alpha=float(self.alpha_entry.get()), random_state=114)
                    elif model_type == "RidgeCV": self.model = RidgeCV(cv=5)
                    elif model_type == "Lasso": self.model = Lasso(alpha=float(self.alpha_entry.get()), random_state=114)
                    elif model_type == "LassoCV": self.model = LassoCV(cv=5, random_state=114)
                    elif model_type == "ElasticNet": self.model = ElasticNet(alpha=float(self.alpha_entry.get()), l1_ratio=float(self.l1_ratio_entry.get()), random_state=114)
                    elif model_type == "ElasticNetCV": self.model = ElasticNetCV(cv=5, random_state=114)
                    elif model_type == "Lojistik Regresyon": self.model = LogisticRegression(random_state=114)
                    elif model_type == "SVR": self.model = SVR(kernel=self.kernel.get())
                    elif model_type == "Decision Tree Regressor": self.model = DecisionTreeRegressor(random_state=114)
                    elif model_type == "Random Forest Regressor": self.model = RandomForestRegressor(n_estimators=int(self.n_estimator.get()), random_state=114)
                    elif model_type == "KNN Classifier": 
                        if getattr(self, "apply_elbow_var", None) and self.apply_elbow_var.get():
                            try:
                                k_values = [int(val.strip()) for val in self.k.get().split(",")]
                                if len(k_values) < 2:
                                    raise ValueError("Eksik Veri")
                                best_k = self.plot_and_find_elbow(x_df_scaled, y_df, k_values, self.knn_metric.get())
                                self.model = KNeighborsClassifier(n_neighbors=best_k, metric=self.knn_metric.get())
                            except ValueError:
                                messagebox.showwarning("Uyarı", "Elbow yöntemi için geçerli birden fazla k değeri giriniz (Örn: 1,3,5,7,9)")
                                self.status_label.grid_forget()
                                return
                        else:
                            k_val = int(self.k.get().split(",")[0].strip())
                            self.model = KNeighborsClassifier(n_neighbors=k_val, metric=self.knn_metric.get())
                    elif model_type == "SVC": self.model = SVC(kernel=self.kernel.get(), random_state=114)
                    elif model_type == "Naive Bayes Classifier": self.model = GaussianNB()
                    elif model_type == "Decision Tree Classifier": self.model = DecisionTreeClassifier(random_state=114, criterion="entropy")
                    elif model_type == "Random Forest Classifier": self.model = RandomForestClassifier(n_estimators=int(self.n_estimator.get()), random_state=114, criterion="entropy")
                    elif model_type == "XGB Classifier": self.model = XGBClassifier(random_state=114)
                    elif model_type == "CATBOOST Classifier": self.model = CatBoostClassifier(iterations=int(self.iterations.get()), learning_rate=float(self.lr.get()), depth=int(self.depth.get()), verbose=False, random_state=114)
                    elif model_type == "Gradiant Boost Classifier": self.model = GradientBoostingClassifier(random_state=114)
                    
                    if self.model is None:
                        messagebox.showerror("Hata", "Model oluşturulamadı. Model tipini kontrol edin.")
                        self.status_label.grid_forget()
                        return
                    
                    validation_method = self.validation_type_var.get()
                    is_regression = "Regressor" in model_type or model_type in ["SVR", "Lineer Regresyon", "Polinomal Regresyon","Lasso","Ridge","ElasticNet","LassoCV","RidgeCV","ElasticNetCV"]

                    if validation_method == "Outofsample":
                        test_size = float(self.test_size_entry.get()) / 100
                        xtrain, xtest, ytrain, ytest = train_test_split(x_df, y_df, test_size=test_size, random_state=114)
                        xtrain_scaled = scaler.fit_transform(xtrain)
                        xtest_scaled = scaler.transform(xtest)                        
                        metrics = self.model_fit_metrics_helper(self.model, xtrain_scaled, xtest_scaled, ytrain, ytest, model_type, is_regression)
                    elif validation_method == "CrossValidation":
                        cv_folds = int(self.cv_folds_entry.get())
                        cv_strategy = KFold(n_splits=cv_folds, shuffle=True, random_state=114) if is_regression else StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=114)
                        scoring_metric = 'r2' if is_regression else 'accuracy'
                        
                        pipeline_model = make_pipeline(StandardScaler(), self.model)
                        
                        scores = cross_val_score(pipeline_model, x_df, y_df, cv=cv_strategy, scoring=scoring_metric)
                        metrics = (f"Cross-Validation ({cv_folds}-Fold):\n"
                                f"Ortalama {scoring_metric.upper()}: {scores.mean():.4f}\n"
                                f"Standart Sapma: {scores.std():.4f}")
                        
                        pipeline_model.fit(x_df, y_df)
                        self.model = pipeline_model 
            
            self.status_label.grid_forget()
            info_text = f"Eğitim Tamamlandı!\nKümelendirme grafiğini inceleyebilirsiniz." if isCluster else f"Eğitim Tamamlandı!\n{metrics}"
            self.mse_label = tk.Label(self.model_details_frame, text=info_text)
            self.mse_label.grid(row=7, column=0, padx=5, pady=5, sticky="w")
            self.show_save_button()
            
        except Exception as e:
            print(e)
            messagebox.showerror("Hata", "Parametreleri Kontrol edin")
    
    def perform_hyperparameter_tuning(self, x_data, y_data, model_type):
        """
        Arayüzden alınan parametrelerle hiperparametre ayarlama işlemini gerçekleştirir.
        """
        base_model_map = {
            "Decision Tree Classifier": DecisionTreeClassifier(random_state=114),
            "Random Forest Classifier": RandomForestClassifier(random_state=114),
            "SVC": SVC(random_state=114, probability=True),
            "KNN Classifier": KNeighborsClassifier(),
            "SVR": SVR(),
            "Ridge": Ridge(),
            "Lasso": Lasso(random_state=114),
            "ElasticNet": ElasticNet(random_state=114),
            "Decision Tree Regressor": DecisionTreeRegressor(random_state=114),
            "Random Forest Regressor": RandomForestRegressor(random_state=114)
        }
        base_model = base_model_map.get(model_type)
        if base_model is None:
            raise ValueError(f"Tuning, {model_type} modeli için tanımlanmamış.")

        param_grid = {}
        for param, config in self.hyperparameter_widgets.items():
            if config['type'] == 'entry':
                values_str = config['widget'].get().strip()
                if values_str:
                    processed_values = []
                    for val in values_str.split(','):
                        val = val.strip()
                        if val.lower() == 'none': processed_values.append(None)
                        else:
                            try: processed_values.append(int(val))
                            except ValueError:
                                try: processed_values.append(float(val))
                                except ValueError: processed_values.append(val)
                    param_grid[param] = processed_values
            elif config['type'] == 'checklist':
                selected_indices = config['widget'].curselection()
                if selected_indices:
                    selected_values = [config['widget'].get(i) for i in selected_indices]
                    final_values = []
                    for v in selected_values:
                        if v.lower() == 'none': final_values.append(None)
                        else:
                            try: final_values.append(int(v))
                            except ValueError:
                                try: final_values.append(float(v))
                                except ValueError: final_values.append(v)
                    param_grid[param] = final_values
        
        if not param_grid:
            raise ValueError("Ayarlama için hiçbir parametre seçilmedi.")
            
        tuner_class = GridSearchCV if self.tuning_method_var.get() == "GridSearchCV" else RandomizedSearchCV
        is_regression = "Regressor" in model_type or model_type in ["SVR", "Ridge", "Lasso", "ElasticNet"]
        cv_strategy = KFold(n_splits=5, shuffle=True, random_state=114) if is_regression else StratifiedKFold(n_splits=5, shuffle=True, random_state=114)
        
        from sklearn.metrics import make_scorer, confusion_matrix
        
        def specificity_metric(y_true, y_pred):
            cm = confusion_matrix(y_true, y_pred)
            if cm.shape[0] == 2:
                tn, fp, fn, tp = cm.ravel()
                return tn / (tn + fp) if (tn + fp) != 0 else 0
            else:
                # Çoklu sınıflandırma için makro averaj Specificity
                res = []
                for i in range(cm.shape[0]):
                    tp = cm[i,i]
                    fn = np.sum(cm[i,:]) - tp
                    fp = np.sum(cm[:,i]) - tp
                    tn = np.sum(cm) - tp - fn - fp
                    res.append(tn / (tn + fp) if (tn + fp) != 0 else 0)
                return np.mean(res)

        if is_regression:
            scoring_metric = {
                'R2': 'r2',
                'MSE': 'neg_mean_squared_error',
                'MAE': 'neg_mean_absolute_error',
                'RMSE': 'neg_root_mean_squared_error'
            }
            refit_metric = 'R2'
        else:
            scoring_metric = {
                'Accuracy': 'accuracy',
                'Precision': 'precision_weighted',
                'Recall': 'recall_weighted',
                'F1_Score': 'f1_weighted',
                'Specificity': make_scorer(specificity_metric)
            }
            refit_metric = 'Accuracy' 
        
        tuner = tuner_class(estimator=base_model, param_grid=param_grid, scoring=scoring_metric, refit=refit_metric, cv=cv_strategy, n_jobs=-1, verbose=1)
        
        xtrain, xtest, ytrain, ytest = train_test_split(x_data, y_data, test_size=0.25, random_state=114)

        self.status_label.config(text=f"{self.tuning_method_var.get()} çalışıyor...")
        self.root.update_idletasks()
        tuner.fit(xtrain, ytrain)
        
        # DEĞİŞTİRİLEN KISIM: Grafiği ve tabloyu gösterecek fonksiyonu çağır
        if getattr(self, "plot_all_tuning_var", None) and self.plot_all_tuning_var.get():
            self.plot_tuning_results(tuner, is_regression)
            
        self.model = tuner.best_estimator_
        
        test_metrics = self.model_fit_metrics_helper(self.model, xtrain, xtest, ytrain, ytest, model_type, is_regression)
        
        # Çıktı metnini alırken 'scoring_metric' tipine göre best_score_ yazdırıyoruz
        best_score_text = f"{tuner.best_score_:.4f}"
        
        tuning_results = (f"{self.tuning_method_var.get()} ile Ayarlama Tamamlandı:\n"
                        f"En İyi CV Skoru: {best_score_text}\n"
                        f"En İyi Parametreler: {tuner.best_params_}\n\n"
                        f"--- Ayrılmış Test Seti Metrikleri ---\n"
                        f"{test_metrics}")
        return tuning_results
    
    
    def plot_tuning_results(self, tuner, is_regression):
        results = pd.DataFrame(tuner.cv_results_)
        
        if is_regression:
            metrics = ['R2', 'MSE', 'MAE', 'RMSE']
            
            fig, axs = plt.subplots(2, 2, figsize=(15, 10))
            fig.suptitle('Tüm Kombinasyonların Regresyon Metrikleri', fontsize=16)
            axs = axs.ravel()
            
            for idx, metric in enumerate(metrics):
                col_name = f'mean_test_{metric}'
                
                # Hata metrikleri sklearn'de negatif olarak hesaplanır, gösterim için pozitife çevir
                if metric in ['MSE', 'MAE', 'RMSE']:
                    plot_data = -results[col_name]
                else:
                    plot_data = results[col_name]
                    
                axs[idx].plot(range(len(results)), plot_data, marker='o', linestyle='-', label=f'Ortalama {metric}')
                
                best_index = tuner.best_index_
                best_val = plot_data[best_index]
                
                axs[idx].scatter(best_index, best_val, color='red', s=150, zorder=5, label=f'En İyi Model (İndeks: {best_index})')
                
                axs[idx].set_title(f'{metric} Değerleri')
                axs[idx].set_xlabel('Kombinasyon İndeksi')
                axs[idx].set_ylabel(metric)
                axs[idx].legend()
                axs[idx].grid(True, linestyle='--', alpha=0.7)
            
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            plt.show()

            self.show_tuning_table(results, metrics, is_regression=True)
        else:
            metrics = ['Accuracy', 'Precision', 'Recall', 'Specificity', 'F1_Score']
            
            fig, axs = plt.subplots(3, 2, figsize=(15, 12))
            fig.suptitle('Tüm Kombinasyonların Sınıflandırma Metrikleri', fontsize=16)
            axs = axs.ravel()
            
            for idx, metric in enumerate(metrics):
                col_name = f'mean_test_{metric}'
                
                axs[idx].plot(range(len(results)), results[col_name], marker='o', linestyle='-', label=f'Ortalama {metric}')
                
                best_index = tuner.best_index_
                axs[idx].scatter(best_index, results.loc[best_index, col_name], color='red', s=150, zorder=5, label=f'En İyi Model (İndeks: {best_index})')
                
                axs[idx].set_title(f'{metric} Değerleri')
                axs[idx].set_xlabel('Kombinasyon İndeksi')
                axs[idx].set_ylabel(metric)
                axs[idx].legend()
                axs[idx].grid(True, linestyle='--', alpha=0.7)
            
            axs[5].axis('off') # 6. boş grafiği gizle
            plt.tight_layout(rect=[0, 0.03, 1, 0.95])
            plt.show()
            
            self.show_tuning_table(results, metrics)
            
    def show_tuning_table(self, results, metrics,is_regression=False):
        """ Tüm hiperparametre kombinasyonlarını ve skorlarını bir Tkinter penceresinde tablo olarak gösterir. """
        table_window = tk.Toplevel(self.root)
        table_window.title("Hiperparametre Kombinasyonları - Detaylı Tablo")
        table_window.geometry("1000x400")
        
        frame = tk.Frame(table_window)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        tree = ttk.Treeview(frame)
        
        vsb = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        hsb = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)
        
        tree.grid(column=0, row=0, sticky='nsew')
        vsb.grid(column=1, row=0, sticky='ns')
        hsb.grid(column=0, row=1, sticky='ew')
        
        frame.grid_columnconfigure(0, weight=1)
        frame.grid_rowconfigure(0, weight=1)
        
        columns = ["Index", "Parametreler"] + metrics
        tree["columns"] = columns
        tree["show"] = "headings"
        
        for col in columns:
            tree.heading(col, text=col)
            if col == "Parametreler":
                tree.column(col, width=400, anchor='w')
            else:
                tree.column(col, width=100, anchor='center')
                
        for index, row in results.iterrows():
            params_str = str(row['params'])
            vals = [index, params_str]
            for m in metrics:
                val = row[f'mean_test_{m}']
                
                if is_regression and m in ['MSE', 'MAE', 'RMSE']:
                    val = -val
                    
                vals.append(f"{val:.4f}")
            tree.insert("", "end", values=vals)
            
    def model_fit_metrics_helper(self, model, x_train, x_test, y_train, y_test, model_name, isRegression):
        print("Eğitim başlıyor..")
        try:
            model.fit(x_train, y_train)
            print(f"{model_name} modeli eğitildi.")
        except Exception as e:
            return f"Model eğitimi sırasında bir hata oluştu: {str(e)}"
        
        print("Tahminler yapılıyor..")
        try:
            y_pred = model.predict(x_test)
            y_train_pred = model.predict(x_train)
        except Exception as e:
            return f"Tahmin sırasında bir hata oluştu: {str(e)}"
        
        # Regresyon için metrikler
        if isRegression:
            print("Regresyon Metrikleri Hesaplanıyor..")
            try:
                mse = mean_squared_error(y_test, y_pred)
                mae = mean_absolute_error(y_test, y_pred)
                rmse = mse**0.5
                r2 = r2_score(y_test, y_pred)
                metrics = f"MSE: {mse:.4f}\nMAE: {mae:.4f}\nRMSE: {rmse:.4f}\nR²: {r2:.4f}"
                
                print("Regresyon detay grafikleri çiziliyor..")
                self.show_regression_model_details_graphs(
                    model, y_pred, y_train_pred, x_train, x_test, y_train, y_test, model_name
                )
            except Exception as e:
                return f"Regresyon metrikleri hesaplanırken bir hata oluştu: {str(e)}"
        
        # Sınıflandırma için metrikler
        else:
            print("Sınıflandırma Metrikleri Hesaplanıyor..")
            try:
                
                print("y_test dtype:", type(y_test))
                print("y_pred dtype:", type(y_pred))

                # Eğer NumPy dizisi değilse, dönüştürün:
                y_test = np.array(y_test)
                y_pred = np.array(y_pred)
                print("y_test dtype:", y_test.dtype)
                print("y_pred dtype:", y_pred.dtype)

                # Tamsayı (integer) değilse dönüştürün
                y_test = y_test.astype(int)
                y_pred = y_pred.astype(int)


                # One-hot encoded y_test ve y_pred kontrolü
                if len(y_test.shape) > 1 and y_test.shape[1] > 1:
                    print( f"ytest boyut sıkınsı..  {len(y_test.shape)}")
                    y_test = np.argmax(y_test, axis=1)  # One-hot encoded y_test'i indirger
                    print(len(y_test.shape))
                if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
                    print( f"ypred boyut sıkıntısı..  {len(y_pred.shape)}")
                    y_pred = np.argmax(y_pred, axis=1)  # One-hot encoded y_pred'i indirger
                    print(len(y_pred.shape))
                
                accuracy = accuracy_score(y_test, y_pred)
                print("Accuracy:", accuracy)
                f1 = f1_score(y_test, y_pred, average='weighted')
                print("f1:", f1)
                precision = precision_score(y_test, y_pred, average='weighted')
                print("precision:",precision)
                recall = recall_score(y_test, y_pred, average='weighted')
                print("recall:", recall)
                cm = confusion_matrix(y_test, y_pred)
                print("cm:", cm)
                metrics = f"Accuracy: {accuracy:.4f}\nF1 Score: {f1:.4f}\nPrecision: {precision:.4f}\nRecall: {recall:.4f}\nConfusion Matrix:\n{cm}"
                
                # Yüksek ihtimal puanı gereken metrikler için kontrol
                y_prob = None
                if hasattr(model, "predict_proba"):
                    y_prob = model.predict_proba(x_test)
                elif hasattr(model, "decision_function"):
                    # Decision function sonucu normalize edilebilir
                    decision_scores = model.decision_function(x_test)
                    if len(decision_scores.shape) > 1:
                        y_prob = softmax(decision_scores, axis=1)  # Normalize
                    else:
                        y_prob = decision_scores
                
                print("Sınıflandırma detay grafikleri çiziliyor..")
                self.show_classification_model_details_graphs( model, x_train, x_test, y_train, y_test, y_pred, y_prob, model_name)
                
                print("Karışıklık matrisi grafiği çiziliyor..")
                self.show_corr_matrix_heatmap(cm, model_name)
            except Exception as e:
                return f"Sınıflandırma metrikleri hesaplanırken bir hata oluştu: {str(e)}"
        
        return metrics
    
    def show_regression_model_details_graphs(self, model, y_test_pred, y_train_pred, X_train, X_test, y_train, y_test, model_type):
        print(model_type)
        if model_type == "Lineer Regresyon":
            import pandas as pd
            y_train_pred = model.predict(X_train)
            y_test_pred = model.predict(X_test)
            test_errors = y_test - y_test_pred

            fig, axs = plt.subplots(2, 2, figsize=(16, 12))
            fig.suptitle('Lineer Regresyon Model Analizi', fontsize=20)

            axs[0, 0].scatter(y_test, y_test_pred, alpha=0.6, color='royalblue', edgecolors='k')
            min_val = min(y_test.min(), y_test_pred.min())
            max_val = max(y_test.max(), y_test_pred.max())
            axs[0, 0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Mükemmel Tahmin')
            axs[0, 0].set_title('Gerçek vs. Tahmin Edilen Değerler (Test Seti)', fontsize=14)
            axs[0, 0].set_xlabel('Gerçek Değerler', fontsize=12)
            axs[0, 0].set_ylabel('Tahmin Edilen Değerler', fontsize=12)
            axs[0, 0].legend()
            axs[0, 0].grid(True)

            axs[0, 1].scatter(y_test_pred, test_errors, alpha=0.6, color='seagreen', edgecolors='k')
            axs[0, 1].axhline(y=0, color='r', linestyle='--', lw=2)
            axs[0, 1].set_title('Hata Grafiği (Test Seti)', fontsize=14)
            axs[0, 1].set_xlabel('Tahmin Edilen Değerler', fontsize=12)
            axs[0, 1].set_ylabel('Hatalar (Gerçek - Tahmin)', fontsize=12)
            axs[0, 1].grid(True)
            
            sns.histplot(test_errors, kde=True, ax=axs[1, 0], color='darkorange')
            axs[1, 0].set_title('Test Hatalarının Dağılımı', fontsize=14)
            axs[1, 0].set_xlabel('Hata Değerleri', fontsize=12)
            axs[1, 0].set_ylabel('Frekans', fontsize=12)
                        
            coefficients = pd.Series(model.coef_, index=self.feature_names).sort_values()
            coefficients.plot(kind='barh', ax=axs[1, 1], color=coefficients.apply(lambda x: 'g' if x > 0 else 'r'))
            axs[1, 1].set_title('Model Katsayıları (Özellik Etkileri)', fontsize=14)
            axs[1, 1].set_xlabel('Katsayı Değeri', fontsize=12)

            plt.tight_layout(rect=[0, 0.03, 1, 0.96])
            plt.show()
        elif model_type == "Lojistik Regresyon":
            # ROC eğrisi ve AUC hesaplama
            fpr, tpr, _ = roc_curve(y_test, y_test_pred)
            auc_score = roc_auc_score(y_test, y_test_pred)

            # Subplot oluşturma
            fig, axs = plt.subplots(1, 1, figsize=(8, 6))
            fig.suptitle('Lojistik Regresyon Modelinin Analizi', fontsize=16)

            # ROC eğrisi grafiği
            axs.plot(fpr, tpr, color='blue', label=f'ROC Eğrisi (AUC = {auc_score:.2f})')
            axs.plot([0, 1], [0, 1], color='red', linestyle='--', label='Rastgele Tahmin')
            axs.set_title('ROC Eğrisi')
            axs.set_xlabel('False Positive Rate')
            axs.set_ylabel('True Positive Rate')
            axs.legend()

            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.show()
        elif model_type == "Decision Tree Regressor":
            print("Decision Tree Grafikleri Çiziliyor")
            X_grid = np.arange(min(X_train), max(X_train), 0.01)
            X_grid = X_grid.reshape((len(X_grid), 1))

            fig, axs = plt.subplots(1, 1, figsize=(14, 6))
            fig.suptitle(f'{model_type} Modelinin Analizi', fontsize=16)
            
            selected_x_column = self.selected_x_columns[0]
            selected_y_column = self.y_column_menu.get()
            plt.scatter(X_train, y_train, color='red')  
            plt.plot(X_grid, model.predict(X_grid), color='blue') 
            plt.title('(Decision Tree Regression)')
            plt.xlabel(selected_x_column)
            plt.ylabel(selected_y_column)
            plt.show()
        elif model_type == "Polinomal Regresyon":
            # Subplot oluşturma
            fig, axs = plt.subplots(1, 2, figsize=(14, 6))
            fig.suptitle('Polinomal Regresyon Modelinin Analizi', fontsize=16)

            # Eğitim verisi grafiği
            axs[0].scatter(X_train, y_train, color='blue', label='Gerçek Eğitim Verileri')
            sort_idx = np.argsort(X_train.flatten())
            axs[0].plot(X_train.flatten()[sort_idx], y_train_pred[sort_idx], 'r-', label='Tahmin Edilen Eğitim Verileri')
            axs[0].set_title('Eğitim Verileri: Öngörü vs. Gerçek Değerler')
            axs[0].legend()

            # Test verisi grafiği
            axs[1].scatter(X_test, y_test, color='blue', label='Gerçek Test Verileri')
            sort_idx = np.argsort(X_test.flatten())
            axs[1].plot(X_test.flatten()[sort_idx], y_test_pred[sort_idx], 'r-', label='Tahmin Edilen Test Verileri')
            axs[1].set_title('Test Verileri: Öngörü vs. Gerçek Değerler')
            axs[1].legend()

            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.show()
        elif model_type == "SVR":
            y_pred = model.predict(X_test)
            residuals = y_test - y_pred

            fig, axs = plt.subplots(1, 2, figsize=(16, 7))
            fig.suptitle('SVR Model Performans Analizi', fontsize=18)

            axs[0].scatter(y_test, y_pred, alpha=0.6, color='royalblue', edgecolors='k', s=50)
            
            min_val = min(y_test.min(), y_pred.min())
            max_val = max(y_test.max(), y_pred.max())
            axs[0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Mükemmel Tahmin')
            
            axs[0].set_title('Gerçek vs. Tahmin Edilen Değerler', fontsize=14)
            axs[0].set_xlabel('Gerçek Değerler (y_test)', fontsize=12)
            axs[0].set_ylabel('Tahmin Edilen Değerler (y_pred)', fontsize=12)
            axs[0].legend()
            axs[0].grid(True)

            axs[1].scatter(y_pred, residuals, alpha=0.6, color='seagreen', edgecolors='k', s=50)
            
            axs[1].axhline(y=0, color='r', linestyle='--', lw=2, label='Sıfır Hatası')
            
            axs[1].set_title('Hata Grafiği (Residuals)', fontsize=14)
            axs[1].set_xlabel('Tahmin Edilen Değerler (y_pred)', fontsize=12)
            axs[1].set_ylabel('Hatalar (Gerçek - Tahmin)', fontsize=12)
            axs[1].legend()
            axs[1].grid(True)
            
            plt.tight_layout(rect=[0, 0.03, 1, 0.95]) 
            plt.show()
        elif model_type == "Random Forest Regressor":
            # Gerekli kütüphaneleri (pandas) içe aktardığınızdan emin olun
            # Subplot oluşturma (2x2'lik bir alan kullanacağız)
            fig, axs = plt.subplots(2, 2, figsize=(15, 12))
            fig.suptitle('Random Forest Regressor Modelinin Analizi', fontsize=16)

            # 1. Gerçek Değerler vs. Tahmin Edilen Değerler Grafiği
            axs[0, 0].scatter(y_test, y_test_pred, alpha=0.6, edgecolors='k', c='lightblue')
            # Mükemmel tahmin çizgisi (45 derece)
            lims = [
                np.min([axs[0, 0].get_xlim(), axs[0, 0].get_ylim()]),
                np.max([axs[0, 0].get_xlim(), axs[0, 0].get_ylim()]),
            ]
            axs[0, 0].plot(lims, lims, 'r--', alpha=0.75, zorder=0, label='Mükemmel Tahmin')
            axs[0, 0].set_xlabel('Gerçek Değerler')
            axs[0, 0].set_ylabel('Tahmin Edilen Değerler')
            axs[0, 0].set_title('Gerçek vs. Tahmin (Test Seti)')
            axs[0, 0].legend()
            axs[0, 0].grid(True)

            # 2. Kalan (Hata) Grafiği
            residuals = y_test - y_test_pred
            axs[0, 1].scatter(y_test_pred, residuals, alpha=0.6, edgecolors='k', c='lightgreen')
            axs[0, 1].axhline(y=0, color='r', linestyle='--')
            axs[0, 1].set_xlabel('Tahmin Edilen Değerler')
            axs[0, 1].set_ylabel('Kalanlar (Hatalar)')
            axs[0, 1].set_title('Kalan Grafiği (Residuals Plot)')
            axs[0, 1].grid(True)

            # 3. Öznitelik Önem Düzeyleri Grafiği
            # X_train'in bir pandas DataFrame olduğunu varsayıyoruz
            if hasattr(X_train, 'columns'):
                feature_names = X_train.columns
            else: # Eğer numpy array ise, genel isimler oluştur
                feature_names = [f'Öznitelik {i+1}' for i in range(X_train.shape[1])]
            
            importances = model.feature_importances_
            forest_importances = pd.Series(importances, index=feature_names).sort_values(ascending=False)
            
            sns.barplot(x=forest_importances.values, y=forest_importances.index, ax=axs[1, 0], palette='viridis')
            axs[1, 0].set_title("Öznitelik Önem Düzeyleri")
            axs[1, 0].set_xlabel("Önem Skoru")
            axs[1, 0].set_ylabel("Öznitelikler")

            # 4. Boş subplot'ı kapatma
            axs[1, 1].axis('off')

            plt.tight_layout(rect=[0, 0, 1, 0.96])
            plt.show()
    
    def show_classification_model_details_graphs(self, model, X_train, X_test, y_train, y_test, y_pred, y_prob, model_type):
        selected_y = self.y_column_menu.get()
        y_classes = self.data[selected_y].unique()
        n_classes = len(y_classes)
        # Karışıklık Matrisi
        cm = confusion_matrix(y_test, y_pred)
        fig, axs = plt.subplots(3, 2, figsize=(15, 15))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axs[0, 0])
        axs[0, 0].set_title('Karışıklık Matrisi')
        axs[0, 0].set_xlabel('Tahmin Edilen Sınıf')
        axs[0, 0].set_ylabel('Gerçek Sınıf')

        # Çok sınıflı bir problemi kontrol et
        print(np.unique(y_test))
        if len(y_test.shape) == 1:
            y_test_bin = label_binarize(y_test, classes=np.unique(y_test))
        else:
            y_test_bin = y_test  # Zaten binarize edilmiş olabilir
        
        if model_type == "SVC":
            # SVC için karar fonksiyonu kullanımı
            try:
                decision_scores = model.decision_function(X_test)
                if len(decision_scores.shape) == 1:
                    decision_scores = np.expand_dims(decision_scores, axis=1)
            except Exception as e:
                print(f"Hata: decision_function çağrısı başarısız. Detay: {e}")
                return
            
            
            # ROC ve Precision-Recall Eğrileri (her sınıf için)
            for i in range(n_classes):
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], decision_scores[:, i])
                roc_auc = auc(fpr, tpr)
                sns.lineplot(x=fpr, y=tpr, ax=axs[0, 1], label=f'Sınıf {y_classes[i]} ROC (AUC = {roc_auc:.2f})')

                precision, recall, _ = precision_recall_curve(y_test_bin[:, i], decision_scores[:, i])
                pr_auc = auc(recall, precision)
                sns.lineplot(x=recall, y=precision, ax=axs[1, 0], label=f'Sınıf {y_classes[i]} PRC (AUC = {pr_auc:.2f})')
        else:
            print(f" Len yPROB {len(y_prob.shape)}")
            # y_prob'un boyutunu kontrol et ve gerekirse 2D hale getir
        if y_prob is not None:
            if len(y_prob.shape) == 1:  # Tek boyutluysa
                y_prob = np.vstack([1 - y_prob, y_prob]).T  # Negatif ve pozitif sınıfları birleştir

        # ROC ve Precision-Recall eğrileri için işlem
        for i in range(n_classes):
            if n_classes == 2:  # İkili sınıflandırma
                if y_prob is not None:
                    fpr, tpr, _ = roc_curve(y_test, y_prob[:, 1])  # Pozitif sınıf için
                    roc_auc = auc(fpr, tpr)
                    sns.lineplot(x=fpr, y=tpr, ax=axs[0, 1], label=f'ROC (AUC = {roc_auc:.2f})')

                    precision, recall, _ = precision_recall_curve(y_test, y_prob[:, 1])
                    pr_auc = auc(recall, precision)
                    sns.lineplot(x=recall, y=precision, ax=axs[1, 0], label=f'PRC (AUC = {pr_auc:.2f})')
            else:  # Çoklu sınıflandırma
                fpr, tpr, _ = roc_curve(y_test_bin[:, i], y_prob[:, i])
                roc_auc = auc(fpr, tpr)
                sns.lineplot(x=fpr, y=tpr, ax=axs[0, 1], label=f'Sınıf {y_classes[i]} ROC (AUC = {roc_auc:.2f})')

                precision, recall, _ = precision_recall_curve(y_test_bin[:, i], y_prob[:, i])
                pr_auc = auc(recall, precision)
                sns.lineplot(x=recall, y=precision, ax=axs[1, 0], label=f'Sınıf {y_classes[i]} PRC (AUC = {pr_auc:.2f})')

        axs[0, 1].set_title('ROC Eğrisi')
        axs[0, 1].set_xlabel('False Positive Rate')
        axs[0, 1].set_ylabel('True Positive Rate')
        axs[0, 1].legend()

        axs[1, 0].set_title('Precision-Recall Eğrisi')
        axs[1, 0].set_xlabel('Recall')
        axs[1, 0].set_ylabel('Precision')
        axs[1, 0].legend()

        # Özelliklerin Önemi (Ağaç tabanlı modeller için)
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
            features = self.feature_names
            sns.barplot(x=importances, y=features, orient="h", ax=axs[1, 1], palette='viridis')
            axs[1, 1].set_title('Özelliklerin Önemi')
        else:
            axs[1, 1].axis('off')

        # Sınıf Dağılımı
        sns.histplot(y_test, ax=axs[2, 1], kde=False, bins=np.arange(len(np.unique(y_test)) + 1) - 0.5)
        axs[2, 1].set_title('Sınıf Dağılımı')
        axs[2, 1].set_xlabel('Sınıf')
        axs[2, 1].set_ylabel('Frekans')

        # Boş bir alan bırakmadan düzenle
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.show()

    def show_corr_matrix_heatmap(self,cm,model_name):
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.xlabel('Predicted')
        plt.ylabel('True')
        plt.title(f'Confusion Matrix for {model_name}')
        plt.show()
    
    def plot_cluster(self,type, X, Y_pred):
        unique_labels = np.unique(Y_pred) 
        colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'cyan', 'magenta']
        
        plt.figure(figsize=(8,6))
        
        for label in unique_labels:
            if label == -1:
                plt.scatter(X[Y_pred == label, 0], X[Y_pred == label, 1], s=50, c='black', label="Noise")
            else:
                plt.scatter(X[Y_pred == label, 0], X[Y_pred == label, 1], s=100, c=colors[label % len(colors)], label=f"Cluster {label}")
        
        plt.title(type)
        plt.legend()
        plt.show()
    
    def show_save_button(self):
        tk.Button(self.model_details_frame, text="Modeli Kaydet", command=self.save_model, cursor="hand2").grid(row=8, column=0, padx=5, pady=5, sticky='w')

    def save_model(self):
        file_path = filedialog.asksaveasfilename(defaultextension=".joblib", filetypes=[("Joblib files", "*.joblib"), ("All files", "*.*")])
        if file_path:
            try:
                joblib.dump(self.model, file_path)
                messagebox.showinfo("Başarı", f"Model başarıyla {file_path} konumuna kaydedildi.")
            except Exception as e:
                messagebox.showerror("Hata", f"Model kaydedilirken hata oluştu: {e}")
    #endregion

#region MAIN
if __name__ == "__main__":
    root = tk.Tk()
    app = MLMasterApp(root)
    root.mainloop()
#endregion        
 
#region TODOS

#TODO: data visualisation geliştirmeler
    '''
        TODO: plt.figure ile birden fazla grafiği tek seferde çizdime => çoklu grafik ekle butonu olucak ona tıklayınca
        satır sütün sayısı girilcek ve ona göre o kadar sayıda grafik bilgisi girme alanı açılacak her biri ayrı ayrı kenarda 
        gözükecek en son olştur deyince büyük ekranda grafikler gözükecek
    '''
#TODO: feature engineering geliştirmeler
    '''
        TODO: Encoding çeşitleri ekle
        TODO:YAPILDI kullanıcı dostu hale getir
        TODO:YAPILDI Yeni sütun isim önerisi
    '''
#TODO: model training geliştirmeler
    '''
        TODO: Scaler Çeşitleri ekle sabit bir StandartScaler olmasın 
        TODO:YAPILDI hiperparametre optimizasyonue ekle : yöntem girilir,değerler girilir
        TODO:YAPILDI cross validation seçeneği ekle
    '''
#TODO: use ai seçeneği ile pandasai kullanma

#TODO: YAPILDI jointplot hatası çözümü , model traininge try except ,model save 
#TODO: YAPILDI grafik kısımlarındaki hata ayıklamalarını detaylandır
#TODO: YAPILDI preproccessinge uniqe ekle
#TODO: YAPILDI feature engineering özellikleri ekle log transform,4 işlem ile yeni columlar oluşturma,date split
#TODO: YAPILDI preprocess ve analiz edilip görselleştirilmiş veriler eğitime hazır model training sayfasında
#TODO: YAPILDI bağımsız ve bağımlı değişken sütunları seçip train test oranını gerip regression classification ya da clustering 
#TODO: YAPILDI kategorilerindeki modelleri seçip parametrelirini girip modeli eğit butonuyla eğitme ve test kısmı ekleme 
#TODO: YAPILDI preprocessing kısmına aykırı verileri ayıklama ekleme
#TODO: YAPILDI model eğitimi kısmında başta işlem türü seçsin (reg,class,clust) işlem türü seçtikten sonra model türü seçme kısmı açılsın sadece o türdekiler gözüksün
#TODO: YAPILDI modele model grafikleri ekle
#TODO: YAPILDI istatistiksel test ve analizler sayfası ekle
#TODO: YAPILDI model training kısmına TabPFN modeli ekle
#endregion 