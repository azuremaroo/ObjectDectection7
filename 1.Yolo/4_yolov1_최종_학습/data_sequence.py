from tensorflow.keras.utils import Sequence

import math
import cv2 as cv
import numpy as np
import os
from tensorflow import keras

class SequenceData(keras.utils.Sequence):

    def __init__(self, model, dir, target_size, batch_size, shuffle=True):
        self.model = model
        self.datasets = []
        if self.model == 'train':
            with open(os.path.join(dir, '2007_train.txt'), 'r') as f:
                self.datasets = self.datasets + f.readlines()
        elif self.model == 'val':
            with open(os.path.join(dir, '2007_val.txt'), 'r') as f:
                self.datasets = self.datasets + f.readlines()
        self.image_size = target_size[0:2]
        self.batch_size = batch_size
        self.indexes = np.arange(len(self.datasets))
        self.shuffle = shuffle

    def __len__(self):
        # num_imgs / batch_size 크기 회수 만큼 __getitem__( ) 호출
        # 결국, num_imgs / batch_size ==> 1 epoch의 동작 임
        # __getitem__( ) 메서드 의 idx 는  fit()함수의 shuffle = False 일 경우 0 ~~ 부터 순차적으로 전달
        num_imgs = len(self.datasets)
        return math.ceil(num_imgs / float(self.batch_size))

    def __getitem__(self, idx):
        # model.fit()의 generator에 의해 __len__() 리턴값 회수 만큼 반복 호출
        # 추출한 batch_indexs 생성
        batch_indexs = self.indexes[idx * self.batch_size:(idx + 1) * self.batch_size]

        # 생성된 batch_indexs 인덱스 활용 datasets 추출
        batch = [self.datasets[k] for k in batch_indexs]

        # batch 크기만큼 x(이미지), y(label) 생성
        X, y = self.data_generation(batch)
        return X, y

    def on_epoch_end(self):
        # 한 epoch 이후 인덱스 서플
        if self.shuffle:
            np.random.shuffle(self.indexes)

    def read(self, dataset):
        dataset = dataset.strip().split()
        image_path = dataset[0]
        label = dataset[1:]

        image = cv.imread(image_path)
        # RGB원본 이미지를 opencv에서 imread()함수이용한 이미지 로딩 배열은 BGR 형태
        # BGR을 원래 RGB형태로 변환해야 원본 이미지 색생이 나옴
        image = cv.cvtColor(image, cv.COLOR_BGR2RGB)
        image_h, image_w = image.shape[0:2]
        image = cv.resize(image, self.image_size)
        image = image / 255.

        label_matrix = np.zeros([7, 7, 25])
        for l in label:
            l = l.split(',')
            l = np.array(l, dtype=np.int)
            xmin = l[0]
            ymin = l[1]
            xmax = l[2]
            ymax = l[3]
            cls = l[4]
            x = (xmin + xmax) / 2 / image_w
            y = (ymin + ymax) / 2 / image_h
            w = (xmax - xmin) / image_w
            h = (ymax - ymin) / image_h
            loc = [7 * x, 7 * y]
            loc_i = int(loc[1])  # 행 이동 좌표
            loc_j = int(loc[0])  # 열 이동 좌표
            y = loc[1] - loc_i   # 한 grid cell의 크기를 1로 보고 중심좌표 encoding
            x = loc[0] - loc_j

            if label_matrix[loc_i, loc_j, 4] == 0:
                label_matrix[loc_i, loc_j, cls + 5] = 1  # 인덱스 5를 기준으로 해당 클래스 위치만 1로 설정
                label_matrix[loc_i, loc_j, :4] = [x, y, w, h]
                label_matrix[loc_i, loc_j, 4] = 1  # response

        return image, label_matrix

    def data_generation(self, batch_datasets):
        images = []
        labels = []

        for dataset in batch_datasets:
            image, label = self.read(dataset)
            images.append(image)
            labels.append(label)

        X = np.array(images)
        y = np.array(labels)

        return X, y
