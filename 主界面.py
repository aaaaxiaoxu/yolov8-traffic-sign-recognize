from PyQt5 import QtWidgets, QtGui, QtCore
from ui import Ui_MainWindow
from PyQt5.QtWidgets import *
import datetime
import time

import cv2
import numpy as np
from PIL import Image
from yolo import YOLO
from PyQt5 import QtCore
QtCore.QCoreApplication.setAttribute(QtCore.Qt.AA_EnableHighDpiScaling)

class MainWindow(QtWidgets.QMainWindow, Ui_MainWindow):
    def __init__(self, parent=None):
        super(MainWindow, self).__init__(parent)
        self.setupUi(self)

        self.lineEdit_pt.setPlaceholderText("  请选择预测模型文件")
        self.lineEdit_pic.setPlaceholderText("   请选择检测图像")
        self.lineEdit_video.setPlaceholderText("   请选择检测视频")
        self.lineEdit_camera.setPlaceholderText("   点击打开摄像头")

        self.comboBox.addItems(["0.1", "0.2", "0.3", "0.4", "0.5", "0.6", "0.7", "0.8", "0.9"])

        self.label_type.setText('')
        self.label_type_2.setText('')
        self.label_pro.setText('')
        self.label_x1.setText('')
        self.label_y1.setText('')
        self.label_x2.setText('')
        self.label_y2.setText('')
        self.label_time.setText('')
        self.label_num.setText('')

        #日期更新

        today = str(datetime.datetime.now().date())

        #获取今天是星期几
        weekday = int(datetime.datetime.now().weekday())

        self.label_13.setText(today.split('-')[0] + '/' + today.split('-')[1]+ '/' + today.split('-')[2])
        if weekday == 0:
            self.label_14.setText('星期一')
        if weekday == 1:
            self.label_14.setText('星期二')
        if weekday == 2:
            self.label_14.setText('星期三')
        if weekday == 3:
            self.label_14.setText('星期四')
        if weekday == 4:
            self.label_14.setText('星期五')
        if weekday == 5:
            self.label_14.setText('星期六')
        if weekday == 6:
            self.label_14.setText('星期日')
        # 设置表格自适应大小
        self.tableWidget.resizeColumnsToContents()
        self.tableWidget.resizeRowsToContents()
        #设置表格行列数
        self.tableWidget.setRowCount(7)
        self.tableWidget.setColumnCount(6)

        self.tableWidget.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        #列自适应，(水平方向占满窗体)
        self.tableWidget.verticalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        #行自适应，(垂直方向占满窗体)

        #行列标题行隐藏

        #self.tableWidget.horizontalHeader().hide() #行
        self.tableWidget.verticalHeader().hide()  #列

        #设置表头
        self.tableWidget.setHorizontalHeaderLabels(['序号', '文件路径', '识别结果','标志含义','置信度','坐标位置'])
        #显示网格线
        self.tableWidget.setShowGrid(True)



        # 点击事件获取所选内容、行列
        self.tableWidget.cellPressed.connect(self.getPosContent)


        #combox
        self.comboBox.setCurrentIndex(4)    # 设置默认显示的值，不设置则默认为0

        self.comboBox.currentIndexChanged.connect(self.change_combox)    # 关联信号与槽

        self.yolo=YOLO()


        self.timer_camera = QtCore.QTimer()  # 定义定时器，用于控制显示视频的帧率 循环倒计时
        self.timer_video = QtCore.QTimer()
        self.cap = cv2.VideoCapture()  # 视频流
        self.CAM_NUM =0   # 为0时表示视频流来自笔记本内置摄像头  1为外置

        self.timer_video.timeout.connect(self.display_video_frame)  # 若定时器结束，则调用show_camera()
        self.timer_camera.timeout.connect(self.show_camera)  # 若定时器结束，则调用show_camera()

        self.pushButton_pic.clicked.connect(self.select_img)  # 选择图像检测
        self.pushButton_video.clicked.connect(self.select_video)  # 选择视频检测
        self.pushButton_camera.clicked.connect(self.button_open_camera_clicked)  # 选择摄像头检测
        self.pushButton_pt.clicked.connect(self.choose_pt)  # 选择模型文件
        self.pushButton_exit.clicked.connect(self.choose_exit)  # 退出系统

        self.detect_flag=0  #用于标记检测方法

        self.name_dict = {
            'pl80': '限速80', 'p6': '禁止非机动车进入', 'p5': '禁止掉头', 'pm55': '限重55t',
            'pl60': '限速60', 'ip': '人行横道', 'p11': '禁止鸣笛', 'i2r': '非机动车车道', 'p23': '禁止左转',
            'pg': '减速让行', 'il80': '最低80时速', 'ph4': '限高4m', 'i4': '机动车行驶',
            'pl70': '限速70', 'pne': '禁止驶入', 'ph4.5': '限高4.5m', 'p12': '禁止二轮摩托车',
            'p3': '禁止小型客车', 'pl5': '禁止人力车', 'w13': '十字交叉', 'i4l': '机动车车道', 'pl30': '限速30',
            'p10': '禁止机动车', 'pn': '禁止车辆临时或长时停放', 'w55': '注意儿童', 'p26': '禁止载货汽车',
            'p13': '禁止载货汽车和拖拉机', 'pr40': '解除40限制速度', 'pl20': '限速20', 'pm30': '限重30t',
            'pl40': '限速40', 'i2': '非机动车行驶', 'pl120': '限速120', 'w32': '施工',
            'ph5': '限高5m', 'il60': '最低60时速', 'w57': '注意行人', 'pl100': '限速100',
            'w59': '注意合流', 'il100': '最低100时速', 'p19': '禁止右转', 'pm20': '限重20t', 'i5': '靠右行驶',
            'p27': '禁止运输危险物车辆', 'pl50': '限速50'
        }

    def choose_exit(self):
        sys.exit()

    def choose_pt(self):
        self.model_path, _ = QFileDialog.getOpenFileName(None, '选择模型文件', '', "*.pth;;All Files(*)")
        print(self.model_path)
        if self.model_path.split('/')[-1] != 'best_epoch_weights.pth':
            self.yolo.generate(self.model_path)
        else:
            self.yolo.generate(self.model_path)

        self.lineEdit_pt.setText('  '+self.model_path.split('/')[-1])



    def change_combox(self):
        print(float(self.comboBox.currentText()))


    def select_video(self):
        self.timer_video.stop()  # 关闭定时器
        self.timer_camera.stop()  # 关闭定时器
        self.cap.release()  # 释放视频流
        self.label_show.clear()  # 清空视频显示区域
        self.label_show.setStyleSheet("background-color: rgb(189, 189, 189);\n"
                                      "border-radius: 12px;")
        self.tableWidget.clearContents()
        self.lineEdit_video.setText('')
        self.lineEdit_pic.setText('')
        self.lineEdit_pic.setPlaceholderText("   请选择检测图像")
        self.lineEdit_video.setPlaceholderText("   请选择检测视频")
        self.lineEdit_camera.setPlaceholderText("   点击打开摄像头")

        self.file_path, _ = QFileDialog.getOpenFileName(None, '选择视频文件', '', 'Video Files (*.mp4 *.avi)')

        if self.file_path:
            self.lineEdit_video.setText(self.file_path)
            self.detect_flag=1
            self.camera = cv2.VideoCapture(self.file_path)
            self.timer_video.start(30)

    def display_video_frame(self):

        flag, self.image = self.camera.read()  # 从视频流中读取

        if flag==True:
            show = cv2.resize(self.image, (741, 431))  # 把读到的帧的大小重新设置为 640x480
            cv2.imwrite('./jietu.jpg', show)
            image = Image.open('./jietu.jpg')
            r_image = self.yolo.detect_image(image, crop=False, count=False,confidence=float(self.comboBox.currentText()))
            r_image.save('./res2.png')
            self.label_show.setStyleSheet("image: url(./res2.png)")  # 将检测出的图片放到界面框中
            self.show_data()

        else:
            self.timer_video.stop()  # 关闭定时器

    def select_img(self):
        self.detect_flag=0
        self.timer_video.stop()  # 关闭定时器
        self.timer_camera.stop()  # 关闭定时器
        self.cap.release()  # 释放视频流
        self.label_show.clear()  # 清空视频显示区域
        self.lineEdit_video.setText('')
        self.lineEdit_pic.setText('')
        self.lineEdit_pic.setPlaceholderText("   请选择检测图像")
        self.lineEdit_video.setPlaceholderText("   请选择检测视频")
        self.lineEdit_camera.setPlaceholderText("   点击打开摄像头")

        self.img_path, _ = QFileDialog.getOpenFileName(None, 'open img', '', "*.png;*.jpg;;All Files(*)")

        if self.img_path:
            print(self.img_path)
            self.lineEdit_pic.setText(self.img_path)

            image = Image.open(self.img_path)
            r_image = self.yolo.detect_image(image, crop=False, count=False,confidence=float(self.comboBox.currentText()))
            r_image=r_image.resize((741,431))
            r_image.save('res3.png')
            self.label_show.setStyleSheet("image: url(./res3.png)")  #将检测出的图片放到界面框中

            self.show_data()

    def button_open_camera_clicked(self):
        self.timer_video.stop()  # 关闭定时器
        self.label_show.clear()  # 清空视频显示区域
        self.label_show.setStyleSheet("background-color: rgb(189, 189, 189);\n"
                                      "border-radius: 12px;")
        if self.timer_camera.isActive() == False:  # 若定时器未启动
                self.detect_flag=2
                flag = self.cap.open(self.CAM_NUM)  # 参数是0，表示打开笔记本的内置摄像头，参数是视频文件路径则打开视频
                if flag == False:  # flag表示open()成不成功
                # https://www.icode9.com/content-4-96818.html
                    msg = QtWidgets.QMessageBox.warning(self, 'warning', "请检查相机于电脑是否连接正确",
                                                                    buttons=QtWidgets.QMessageBox.Ok)
                else:
                    self.lineEdit_camera.setPlaceholderText("   点击关闭摄像头")
                    self.timer_camera.start(30)  # 定时器开始计时30ms，结果是每过30ms从摄像头中取一帧显示

        else:
            self.timer_camera.stop()  # 关闭定时器
            self.cap.release()  # 释放视频流
            self.label_show.clear()  # 清空视频显示区域
            self.label_show.setStyleSheet("background-color: rgb(189, 189, 189);\n"
                                          "border-radius: 12px;")
            self.tableWidget.clearContents()
            self.lineEdit_pic.setPlaceholderText("   请选择检测图像")
            self.lineEdit_video.setPlaceholderText("   请选择检测视频")
            self.lineEdit_camera.setPlaceholderText("   点击打开摄像头")


    def show_camera(self):

        flag, self.image = self.cap.read()  # 从视频流中读取
        show = cv2.resize(self.image, (741, 431))  # 把读到的帧的大小重新设置为 640x480
        cv2.imwrite('./jietu.jpg', show)
        image = Image.open('./jietu.jpg')
        r_image = self.yolo.detect_image(image, crop=False, count=False,confidence=float(self.comboBox.currentText()))
        r_image.save('./res2.png')
        self.label_show.setStyleSheet("image: url(./res2.png)")  #将检测出的图片放到界面框中
        self.show_data()

    def show_data(self):
        self.tableWidget.clearContents()
        self.excel_data=[]
        with open('time.txt','r')as fb:
            time_data=fb.read()
        self.label_time.setText(time_data)
        with open('res.txt','r')as fb:
            data=fb.readlines()

        self.label_num.setText(str(len(data)))

        self.tableWidget.setRowCount(len(data))

        if data:
            for num,i in enumerate(data):
                self.label_type.setText(i.strip().split('+')[0])
                self.label_type_2.setText(self.name_dict[i.strip().split('+')[0]])
                self.label_pro.setText(i.strip().split('+')[1]+'%')
                self.label_x1.setText(i.strip().split('+')[2])
                self.label_y1.setText(i.strip().split('+')[3])
                self.label_x2.setText(i.strip().split('+')[4])
                self.label_y2.setText(i.strip().split('+')[5])
                if self.detect_flag==0:
                    path=self.img_path
                elif self.detect_flag==1:
                    path=self.file_path
                elif self.detect_flag==2:
                    path='camera'
                self.excel_data.append(
                    [str(num+1),path,i.strip().split('+')[0],self.name_dict[i.strip().split('+')[0]],
                     i.strip().split('+')[1]+'%',
                     [i.strip().split('+')[2],i.strip().split('+')[3],i.strip().split('+')[4],i.strip().split('+')[5]]
                     ]
                )

            for row, item in enumerate(self.excel_data):
                for column, data in enumerate(item):
                    self.tableWidget.setItem(row, column, QtWidgets.QTableWidgetItem(str(data)))
        else:
            self.label_type.setText('')
            self.label_type_2.setText('')
            self.label_pro.setText('')
            self.label_x1.setText('')
            self.label_y1.setText('')
            self.label_x2.setText('')
            self.label_y2.setText('')



    # 获取选中行列、内容
    def getPosContent(self, row, col):

        try:

            content = self.tableWidget.item(row, col).text()
            print("选中行：" + str(row))
            print('选中内容:' + content)

            self.label_type.setText(self.excel_data[row][2])
            self.label_type_2.setText(self.excel_data[row][3])
            self.label_pro.setText(self.excel_data[row][4])
            self.label_x1.setText(self.excel_data[row][5][0])
            self.label_y1.setText(self.excel_data[row][5][1])
            self.label_x2.setText(self.excel_data[row][5][2])
            self.label_y2.setText(self.excel_data[row][5][3])

        except:
            print('选中内容为空')





if __name__ == "__main__":
    import sys

    app = QtWidgets.QApplication(sys.argv)
    mainWindow = MainWindow()
    mainWindow.show()
    sys.exit(app.exec_())