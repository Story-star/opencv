import cv2
import matplotlib.pyplot as plt
import numpy as np

def show_img(img,name='Image'):
  cv2.imshow(name, img)
  cv2.waitKey(0) 
  cv2.destroyAllWindows()
def sort_contours(contours):
  return sorted(contours, key=lambda x: cv2.boundingRect(x)[0])

#——————————————————————操作界面——————————————————————————————————————
#填写你的图片序号
image_code = "02"

#——————————————————————操作界面——————————————————————————————————————

#处理模板
img=cv2.imread(r'img\ocr_a_reference.png')
img_gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
ref=cv2.threshold(img_gray, 10, 255, cv2.THRESH_BINARY_INV)[1]
ref_conts, hierarchy = cv2.findContours(ref, cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
ref_conts= sort_contours(ref_conts)
ref_conts_img = cv2.drawContours(img.copy(),ref_conts,5,(0,0,255),2)
#show_img(ref_conts_img,'reference contours')
#print(len(ref_conts))

digitals = [] #模板列表
for (i,c) in enumerate(ref_conts):
  x,y,w,h = cv2.boundingRect(c)
  roi = ref[y:y+h,x:x+w]
  roi=cv2.resize(roi,(57,88))
  digitals.append(roi)
#show_img(digitals[0])

#读取输入图像
image = cv2.imread(r'img\credit_card_{}.png'.format(image_code))

#resize图像，保持宽高比不变，宽度为300
h, w = image.shape[:2]
new_w = 300
new_h = int(h * (new_w / w))
image = cv2.resize(image, (new_w, new_h))

#将图像转换为灰度图像
image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
cv2.imwrite('cards/1gray.png',image_gray)

#设置卷积核，十分重要，可适度调整以获得更好的效果
kernel1=np.ones((3,3),np.uint8)
kernel2 = np.ones((3,13),np.uint8)

#顶帽操作提取亮区域
image_tophat = cv2.morphologyEx(image_gray, cv2.MORPH_TOPHAT, kernel1,borderType=cv2.BORDER_CONSTANT,borderValue=255) 
cv2.imwrite('cards/2tophat.png',image_tophat) 
# show_img(np.hstack([image_gray, image_tophat]))

#边缘检测
image_canny=cv2.Canny(image_tophat,90,160)
cv2.imwrite('cards/3canny.png',image_canny)

#进行闭运算联通数字区域
image_close=cv2.morphologyEx(image_canny, cv2.MORPH_CLOSE,kernel2)
cv2.imwrite('cards/4close.png',image_close)


#提取外轮廓
image_conts, hierarchy = cv2.findContours(image_close, cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

# 过滤掉面积太小的轮廓
min_area = 400  # 可根据实际效果调整此阈值
image_conts = [c for c in image_conts if cv2.contourArea(c) > min_area]
image_conts_img = cv2.drawContours(image.copy(),image_conts,-1,(0,0,255),2)
#show_img(image_conts_img)

#算出长宽比最相近的4个轮廓即为卡号的轮廓
image_conts=sorted(image_conts, key=lambda x: cv2.boundingRect(x)[2]/cv2.boundingRect(x)[3])#按长宽比排序
min_diff=99999999999
for i in range(len(image_conts)-3):
  conts_diff=cv2.boundingRect(image_conts[i+3])[2]/cv2.boundingRect(image_conts[i+3])[3] - cv2.boundingRect(image_conts[i])[2]/cv2.boundingRect(image_conts[i])[3]
  if conts_diff < min_diff :
    min_diff = conts_diff
    k=i
image_conts=image_conts[k:k+4]

image_conts=sort_contours(image_conts)
image_conts_img = cv2.drawContours(image.copy(),image_conts,-1,(0,0,255),1)
#show_img(image_conts_img)

#对每个轮廓进行处理
for cont in image_conts:
  x,y,w,h=cv2.boundingRect(cont)
  roi=image_tophat[y-3:y+h+3,x-3:x+w+3]
  #对每个轮廓进行二值化
  roi_binary=cv2.threshold(roi,0,255,cv2.THRESH_BINARY|cv2.THRESH_OTSU)[1]
  roi_conts, hierarchy = cv2.findContours(roi_binary, cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  if len(roi_conts) != 4:
    roi_binary = cv2.morphologyEx(roi_binary, cv2.MORPH_CLOSE, kernel1) #闭操作连接数字
    roi_conts, hierarchy = cv2.findContours(roi_binary, cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  #show_img(roi_binary)
  roi_conts=sort_contours(roi_conts)
  
  for c in roi_conts:
    x,y,w,h=cv2.boundingRect(c)
    roi=roi_binary[y:y+h,x:x+w]
    roi=cv2.resize(roi,(57,88))
    #show_img(roi)
    #show_img(roi)
    #模板匹配
    scores = []
    for digit in digitals:
      result = cv2.matchTemplate(roi, digit, cv2.TM_CCOEFF)
      (_, score, _, _) = cv2.minMaxLoc(result)
      scores.append(score)
    max_value = max(scores)
    print(scores.index(max_value),end=' ')
  print("\n")