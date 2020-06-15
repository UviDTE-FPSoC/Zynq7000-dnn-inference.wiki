This section is dedicated to port model-zoo repository pre-trained models to ZedBoard. The coverage of the section includes the optimization process, compilation and application creation. All the models donwloaded from this repository have already been frozen, therefore there is no need to use the DNNDK v3.1 package `freeze` tool. [Here](https://github.com/Xilinx/AI-Model-Zoo) there is a link to the Xilinx model-zoo repository, source of all the models used in this section.

As a quick reminder, all models in this page are quantized to 8-bit integers, as the DPU IP block where the DNN are executed on the ZedBoard uses 8-bit signed integers to represent its variables. Moreover, the image pre-processing established for each of the models is indicated in the README.md file included in the archives downloaded from the [AI Model-Zoo repository](https://github.com/Xilinx/AI-Model-Zoo/tree/7f3456b26724cc649960e3b6924488859eebe489). The calibration and evaluation of all the models is done with images from the ImageNet validation dataset [LSVRC2012](http://academictorrents.com/collection/imagenet-2012).

Table of Contents
-----------------
- [Caffe DNN models](#caffe-dnn-models)
- [TensorFlow DNN models](#tensorflow-dnn-models)
  - [tf_Inceptionv1](#tf-inceptionv1)
    - [Quantization of tf_Inceptionv1](#quantization-of-tf_inceptionv1)
    - [Compilation of tf_Inceptionv1](#compilation-of-tf_inceptionv1)
    - [Programming the application for tf_inceptionv1](#programming-the-application-for-tf_inceptionv1)
  - [tf_Inceptionv3](#tf-inceptionv3)
  - [tf_Mobilenetv1](#tf-mobilenetv1)
  - [tf_Mobilenetv2](#tf-mobilenetv2)



Caffe DNN models
----------------
No Caffe models have been tried out up to this point.





TensorFlow DNN models
---------------------
This section gives a walkthrough some of the state of the art neural networks with the TensorFlow framework. From all the models exposed in this section, the tf_inceptionv1 is the only one that has all the details and indications to be implemented. The rest of the models have a simplified explanation to avoid repetition, as the process is very similar for all models.



### tf_Inceptionv1

The first step to create an application for the TensorFlow inceptionv1 model is to download the pre-trained model [here](https://www.xilinx.com/bin/public/openDownload?filename=tf_inceptionv1_imagenet_224_224_1.1.zip). The name of this model in the repository is `tf_inceptionv1_imagenet_224_224_3G_1.1`. This name indicates that the model uses the TensorFlow framework, `tf`, the name of the network itself, `inceptionv1`, the dataset it was trained with, `imagenet`, the size of the images it was trained with, `224x224`, the computation of the model (how many GPOS per image), `3G` and the version of Vitis-AI the network was trained for, `v1.1`.

In this application the target device is a ZedBoard, therefore we are using the DNNDK v3.1 rather than Vitis-AI v1.1, which won't be a problem at all. (Vitis-AI v1.1 is the last Xilinx release for AI inference, but isn't compatible with arm32 processors). It is important to use this same exact pre-processing in the quantization and evaluation parts, as its the pre-processing implemented when training the DNNs. If you use a different pre-processing, the accuracy of your results will most likely drop.

-----------------------------------------------------------------------------

#### Quantization of tf_Inceptionv1

The quantization of the model requires two main steps. First of all, the pre-processing of the calibration images, due to the fact that they are not pre-processed in the frozen graph. To do this task, we create two python scripts, one with the operations that are going to take place, and another one with the definition of the functions.

```python
from inception_v1_preprocessing import *

# calib_image_dir = "../../calibration_data/imagenet_images/"
calib_image_dir = "/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_images/"
# calib_image_list = "../../calibration_data/imagenet_calib.txt"
calib_image_list = "/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_calib.txt"
calib_batch_size = 1
def calib_input(iter):
  images = []
  line = open(calib_image_list).readlines()
  for index in range(0, calib_batch_size):
    curline = line[iter * calib_batch_size + index]
    calib_image_name = curline.strip()
    image = cv2.imread(calib_image_dir + calib_image_name)
    image = mean_image_subtraction(image)
    image = central_crop(image, 0.875)
    image = cv2.resize(image, (224, 224))
    image = normalize(image)
    images.append(image)
  return {"input": images}
```

```python
import cv2
from sklearn import preprocessing

def mean_image_subtraction(image):
  B, G, R = cv2.split(image)
  image = cv2.merge([R, G, B])
  return image

def central_crop(image, scale=1.0):
  center_y = image.shape[0] / 2
  center_x = image.shape[1] / 2
  width_scaled = image.shape[1]*scale
  height_scaled = image.shape[0]*scale

  left_x = center_x - width_scaled / 2
  right_x = center_x + width_scaled / 2
  top_y = center_y - height_scaled / 2
  bottom_y = center_y + height_scaled / 2

  return image[int(top_y):int(bottom_y), int(left_x):int(right_x)]

def normalize(image):
  image=image/255.0
  image=image-0.5
  image=image*2
  return image
```

The pre-processing of the images is indicated in the README.md file of the model. For tf_inceptionv1, the images are going to be crop from the central region to an 87.5% of the image  and resized with the `cv2.resize` function from `OpenCV`. This operation makes sure all input images are `224x224` pixels. Afterwards, bgr2rgb function is implemented, as the images are loaded in the BGR format by OpenCV. The last step is to apply normalization is applied to convert the images to `RGB` format and to make sure all the image layer values are in the -1 to 1 range.

Once the pre-processing script is ready, a quantization script is going to be created, `decent_q.sh`. It is important to make sure the input and ouput node names are correctly indicated. To check these names, enter the inception_v4 directory downloaded from the model-zoo repository, enter the float folder and execute the following command.

```
cd float

decent_q inspect --input_frozen_graph inception_v1_inference.pb
```

One posibility for both the input and the output node is found.

```
Op types used: 297 Const, 231 Identity, 58 Conv2D, 57 FusedBatchNorm, 57 Relu, 13 MaxPool, 9 ConcatV2, 2 Reshape, 1 AvgPool, 1 BiasAdd, 1 Placeholder, 1 Shape, 1 Softmax, 1 Squeeze

Found 1 possible inputs: (name=input, type=float(1), shape=[?,224,224,3])
Found 1 possible outputs: (name=InceptionV1/Logits/Predictions/Reshape_1, op=Reshape)
```

With this information, create the quantization script, making sure you input the correct image sizes, node names and frozen graph input.

```
decent_q quantize \
  --input_frozen_graph ./float/inception_v1_inference.pb \
  --input_nodes input \
  --input_shapes ?,299,299,3 \
  --output_nodes InceptionV1/Logits/Predictions/Reshape_1 \
  --input_fn inception_v1_input_fn.calib_input \
  --method 1 \
  --gpu 0 \
  --calib_iter 100 \
```

Run the quantization script, `sh decent_q.sh`, which should print this output if properly executed.

```
INFO: Checking Float Graph...
INFO: Float Graph Check Done.
INFO: Calibrating for 100 iterations...
100% (100 of 100) |######################| Elapsed Time: 0:00:39 Time:  0:00:39
INFO: Calibration Done.
INFO: Generating Deploy Model...
[DEPLOY WARNING] Node InceptionV1/Logits/Predictions/Reshape_1(Type: Reshape) is not quantized and cannot be deployed to DPU,because it has unquantized input node: InceptionV1/Logits/Predictions/Softmax. Please deploy it on CPU.
INFO: Deploy Model Generated.
********************* Quantization Summary *********************      
INFO: Output:       
  quantize_eval_model: ./quantize_results/quantize_eval_model.pb       
  deploy_model: ./quantize_results/deploy_model.pb
```

Once the quantization model has been correctly created, we are going to evaluate both the frozen and quantized models and compare the loss in accuracy. To do this we use the evaluation script from subsection [Output and Evaluation](dnndk-v3.1-package-workflow#output-and-evaluation) at page [DNNDK v3.1 package workflow](dnndk-v3.1-package-workflow). Now, add to the beggining of your `inception_v1_input_fn.py` the following code needed for the evaluation.

```python
from inception_v3_preprocessing import *

def eval_input(iter, eval_image_dir, eval_image_list, class_num, eval_batch_size):
  images = []
  labels = []
  line = open(eval_image_list).readlines()
  for index in range(0, eval_batch_size):
    curline = line[iter * eval_batch_size + index]
    [image_name, label_id] = curline.split(' ')
    image = cv2.imread(eval_image_dir + image_name)
    image = mean_image_subtraction(image)
    image = central_crop(image, 0.875)
    image = cv2.resize(image, (224, 224))
    #image = cv2.normalize(image, image, 0, 1, cv2.NORM_MINMAX, cv2.CV_32FC3)
    image = normalize(image)
    images.append(image)
    labels.append(int(label_id) + 1)
  lb = preprocessing.LabelBinarizer()
  lb.fit(range(0, class_num))
  labels = lb.transform(labels)
  return {"input": images, "labels": labels}

# calib_image_dir = "../../calibration_data/imagenet_images/"
...

```

This step includes the same image pre-processing used for quantization to the images used for evaluation. You are now ready to call the evaluation of the frozen graph with the following script. The evaluation is performed with 2500 images.

```
#!/bin/sh

set -e

# Please set your imagenet validation dataset path here,
IMAGE_DIR=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_images/
IMAGE_LIST=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/val.txt

# Please set your batch size settings here, #IMAGES = VAL_BATCHES * BATCH_SIZE
# Commonly there are 5w image in total for imagenet validation dataset
EVAL_BATCHES=50	    #1000
BATCH_SIZE=50

python inception_v1_eval.py \
  --input_frozen_graph ./float/inception_v1_inference.pb \
  --input_node input \
  --output_node InceptionV1/Logits/Predictions/Reshape_1 \
  --eval_batches $EVAL_BATCHES \
  --batch_size $BATCH_SIZE \
  --eval_image_dir $IMAGE_DIR \
  --eval_image_list $IMAGE_LIST \
  --gpu 0
```

You can copy the avobe code and save it with the extension `.sh` and run it with the command `sh <name>.sh` with the `decent` environment activated. The result should be the following.

```
Start Evaluation for 10 Batches...
100% (10 of 10) |#############################################| Elapsed Time: 0:00:09 Time:  0:00:09
Accuracy: Top1: 0.6839999973773956, Top5: 0.8740000009536744
```

Now, repeat the same proccess -for the quantization model.

```
#!/bin/sh

set -e

# Please set your imagenet validation dataset path here,
IMAGE_DIR=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_images/
IMAGE_LIST=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/val.txt

# Please set your batch size settings here, #IMAGES = VAL_BATCHES * BATCH_SIZE
# Commonly there are 5w image in total for imagenet validation dataset
EVAL_BATCHES=50		#1000
BATCH_SIZE=50

python inception_v1_eval.py \
  --input_frozen_graph quantize_results/quantize_eval_model.pb \
  --input_node input \
  --output_node InceptionV1/Logits/Predictions/Reshape_1 \
  --eval_batches $EVAL_BATCHES \
  --batch_size $BATCH_SIZE \
  --eval_image_dir $IMAGE_DIR \
  --eval_image_list $IMAGE_LIST \
  --gpu 0
```

The result of the evalutaion should be similar to this one.

```
Start Evaluation for 10 Batches...
100% (10 of 10) |########################| Elapsed Time: 0:00:43 Time:  0:00:43
Accuracy: Top1: 0.6540000021457673, Top5: 0.8699999928474427
```

|Accuracy|Frozen Graph      |Quantized Graph   |
|--------|------------------|------------------|
|Top1    |0.6992            |0.6816            |
|Top5    |0.8964            |0.8880            |

-----------------------------------------------------------------------------


#### Compilation of tf_Inceptionv1

The compilation process is performed with the DNNC tool, for which we create the following script.

```
#!/usr/bin/env bash

net="inception_v1"
CPU_ARCH="arm32"
DNNC_MODE="debug"
dnndk_board="ZedBoard"
dnndk_dcf="../dcf/custom_zedboard.dcf"

echo "Compiling Network ${net}"

# Work space directory
work_dir=$(pwd)

# Path of caffe quantization model
model_dir=${work_dir}/quantize_results
# Output directory
output_dir="dnnc_output"

tf_model=${model_dir}/deploy_model.pb

DNNC=dnnc

# Get DNNDK config info
if [ ! -f /etc/dnndk.conf ]; then
    echo "Error: Cannot find /etc/dnndk.conf"
    exit 1
else
    tmp=$(grep "DNNDK_VERSION=" /etc/dnndk.conf)
    dnndk_version=${tmp#DNNDK_VERSION=}
    dnndk_version=${dnndk_version#v}
    echo "DNNDK      : $dnndk_version"
    echo "Board Name : $dnndk_board"
    echo "DCF file   : $dnndk_dcf"
fi

if [ ! -d "$model_dir" ]; then
    echo "Can not found directory of $model_dir"
    exit 1
fi

[ -d "$output_dir" ] || mkdir "$output_dir"

echo "CPU Arch   : $CPU_ARCH"
echo "DNNC Mode  : $DNNC_MODE"
echo "$(dnnc --version)"
$DNNC   --parser=tensorflow                         \
       --frozen_pb=${tf_model}                     \
       --output_dir=${output_dir}                  \
       --dcf=${dnndk_dcf}                          \
       --mode=${DNNC_MODE}                         \
       --cpu_arch=${CPU_ARCH}                      \
       --net_name=${net}
```

When creating a ZedBoard application it is important to make sure the CPU Arch selected is `arm32`, otherwise the DPU model won't work. It is also important to specify where is your board `.dcf` file located. If you are using the Petalinux Xilinx image for ZedBoard, that can be donwloaded [here](https://www.xilinx.com/products/design-tools/ai-inference/ai-developer-hub.html#edge), you'll find this file in the `<dnndk_package_v3.1_directory>/host_x86/dcf/ZedBoard.dcf`. If you are using the custom project created in this guide, you can generate the `.dcf` file with the `DLet` tool as explained in section [DLet](dnndk-v3.1-package-workflow#dlet), in the page [DNNDK v3.1 package workflow](dnndk-v3.1-package-workflow).

```
Compiling Network inception_v1
DNNDK      : 3.1
Board Name : ZedBoard
DCF file   : ../dcf/custom_zedboard.dcf
CPU Arch   : arm32
DNNC Mode  : debug
dnnc version v3.00
DPU Target : v1.4.0
Build Label: Aug  9 2019 05:23:25
Copyright @2019 Xilinx Inc. All Rights Reserved.

[DNNC][Warning] layer [InceptionV1_Logits_SpatialSqueeze] (type: Squeeze) is not supported in DPU, deploy it in CPU instead.
[DNNC][Warning] layer [InceptionV1_Logits_Predictions_Softmax] (type: Softmax) is not supported in DPU, deploy it in CPU instead.

DNNC Kernel topology "inception_v1_kernel_graph.jpg" for network "inception_v1"
DNNC kernel list info for network "inception_v1"
                               Kernel ID : Name
                                       0 : inception_v1_0
                                       1 : inception_v1_1

                             Kernel Name : inception_v1_0
--------------------------------------------------------------------------------
                             Kernel Type : DPUKernel
                               Code Size : 0.27MB
                              Param Size : 6.31MB
                           Workload MACs : 2996.75MOPS
                         IO Memory Space : 0.76MB
                              Mean Value : 0, 0, 0,
                              Node Count : 76
                            Tensor Count : 110
                    Input Node(s)(H*W*C)
InceptionV1_InceptionV1_Conv2d_1a_7x7_Conv2D(0) : 224*224*3
                   Output Node(s)(H*W*C)
InceptionV1_Logits_Conv2d_0c_1x1_Conv2D(0) : 1*1*1001


                             Kernel Name : inception_v1_1
--------------------------------------------------------------------------------
                             Kernel Type : CPUKernel
                    Input Node(s)(H*W*C)
       InceptionV1_Logits_SpatialSqueeze : 1*1*1001
                   Output Node(s)(H*W*C)
  InceptionV1_Logits_Predictions_Softmax : 1*1*1001
```

With this output we now know the name of the input and output boundary nodes of the DPU (`InceptionV1_InceptionV1_Conv2d_1a_7x7_Conv2D` and `InceptionV1_Logits_Conv2d_0c_1x1_Conv2D` respecively), which we need to comunicate the ZedBoard's CPU with the DPU, the name of the DPU kernel(`inception_v1_0`) and the layers that are not supported by the DPU which have to be included in the CPU kernel (`softmax layer`).

-------------------------------------------------------------------------------------------

#### Programming the application for tf_inceptionv1


1. **Timer to measure DPU and CPU processing time**.

The timers of both Cortex-A9 processors are clocked at 1/2 the CPU frequency `CPU_3x2x`. Both processors have each one 32-bit timer, and they also share a 64-bit one.

The equation to select the prescaler of all the processor timers is the following:

`((PRESCALER_value + 1)*(Load_value + 1))/PERIPHCLK`

The equation gives the interval value for a given prescaler, being PERIPHCLK the CPU clock and Load_value the value you have to load into the clock register in order to stablish the required timing.

If CPU clock has been set to 6:2:1, the frequency is 400 MHz, while if the CPU is set to 4:2:1, the frequency is 300 MHz.

This means that `PERIPHCLK = 200 MHz` in the case of the Vivado project presented in this guide. For this application, we are going to create a timer that counts up to 1 second, whith as much precission as possible, as the time we want to count shouldn't ever surpass half a second.

We are therefore going to use the Global timer, as it is 64-bit. Withoug a prescaler, the maximum time we can count is calculated as follows:

`max_time_no_prescaler = ((0 + 1)*(2^32 + 1))/200000000 = 21.47 sec.`

This means that we can set the prescaler to 0 as we can count more than enough time. Anyways, the DPU has a timer with a precision of one microsecond to measure the execution time of the layers ran by the DPU, therefore, the CPU timer is going to be set to the same precission. We want to know the prescale value needed when so that each time the counter is incremented, the time passed is `counted_time = 1 us`.

```
counted_time = ((Prescaler + 1)*(Load_value + 1))/PERIPHCLK

Prescaler = [(counted_time*PERIPHCLK)/(Load_value + 1)] - 1

Prescaler = [( 1us * 200MHz)/(0 + 1)] - 1 = 199
```

If we set a prescaler equal to 199, each time the timer counter is decreased, one us has passed.

The timer is going to be handled with the [xscutimer.h](https://xilinx.github.io/embeddedsw.github.io/scutimer/doc/html/api/xscutimer_8h.html) library. There is several datatypes and functions that are necessary to use this library, which are now detailed.

- **XScuTimer**: it is a driver instance data. It is necessary by the user to allocate a variable of this type for every timer device in the system. The API functions of the variable have a pointer of this variable as an argument. The variable can be declared with the `static` keyword asure the memory space allocated for the variable lasts the lifetime of the program.

- **XScuTimer_Config**: struct datatype that contains information of the timer device. The device unique ID, stored as `u16` and its BaseAddr, stored as `u32`.

-**XScuTimer_LookupConfig(u16 DeviceID)**: Looks up the device configuration based on the unique device ID. The function returns a pointer to the configuration table entry corresponding to the given device ID, or NULL if no match is found.

- **XScuTimer_CfgInitialize(XScuTimer *InstancePtr, XScuTimer_Config *ConfigPtr, u32 EffectiveAddress)**: initialices a timer driver or instance. This function has to be called before the driver is called by other functions. The first parameter is a pointer to a `XScuTimer` object, the second a pointer to the configuration structure and the last one the address of the timer, which is a part of the previous structure. Returns "XST_SUCCESS" if initialization was successful or "XST_DEVICE_IS_STARTED" if the device has already been started.

- **XScuTimer_SelfTest(XScuTimer *InstancePtr)**: Runs a self test on the timer. This test clears the timer enable bit in the control register, writes to the timer load register and verifies the value read back matches the value written and restores the control register and the timer load register. It takes in a pointer to a XScuTimer object as an argument and returns a "XST_SUCCESS" if the test was successful or "XST_FAILURE" if it wasn't.

- **XScuTimer_SetPrescaler(XScuTimer *InstancePtr, u8 PrescalerValue)**: Function that sets the 8-bit prescaler to the timer control register. It's arguments are an instance to the a XScuTimer instance and the prescaler value.

- **XScuTimer_LoadTimer(InstancePtr, Value)**: Write to the timer load register. This also updates the timer counter register with the new value. In fact, if manually programed, unless it is neccesary to use the autoreload mode, it is not neccessary to use the load register, and the starting value can directly be loaded to the counter register. Takes as arguments a pointer to the XScuTimer instance and the value that is going to be loaded, typically in hexadecimal format (TIMER_LOAD_VALUE in the example code).

- **XScuTimer_Start**: starts the timer and has no return value.

- **XScuTimer_Stop**: stops the timer and has no return value.

- **XScuTimer_GetCounterValue(XScuTimer *InstancePtr)**: Returns the current timer counter register value, taking as an argument an instance of `XScuTimer`.

An example code is shown now, stablishing a timer for which each counter decrement is 1 us.


```c++
#include xscutimer.h

/* Timer */
#define TIMER_LOAD_VALUE    "0xFFFFFFFF"
#define TIMER_DEVICE_ID		XPAR_XSCUTIMER_0_DEVICE_ID

static XScuTimer Timer;



void timer_manager(int mode, unsigned long &time_stop) {

  switch (mode) {
    case 0 :  //timer start
      //set prescaler if needed here
      XScuTimer_LoadTimer(&Timer, TIMER_LOAD_VALUE);
      XScuTimer_Start(&Timer);
      break;
    case 1 :
      XScuTimer_Stop(&Timer);
      time_stop = XScuTimer_GetConunterValue(&Timer);
      break;
  }
}

counted_time(unsigned long &time_stop, uint8_t &prescaler) {
  unsigned long time_start = 0xFFFFFFFF;
  unsigned long time_value = time_start - time_stop + 1;
  cout << "\nInference execution time = " << time_value << " us".

}



int main(void) {
  XScuTimer_Config *TMRconfigPtr;
  uint8_t prescaler = 199;

  /* Initialize and self test the private timer of Cortex-A9 */
  TMRConfigPtr = XScuTimer_LookupConfig(TIMER_DEVICE_ID);
  XScuTimer_CfgInitialize(&Timer, TMRConfigPtr,TMRConfigPtr->BaseAddr);
  XScuTimer_SelfTest(&Timer);
  XScuTimer_SetPrescaler(&Timer, prescaler);

  unsigned long stop_value;
  timer_manager(0, stop_value); // start timer
  timer_manager(1, stop_value); // stop timer
  counted_time(stop_value, prescaler);

}
```

-----------------------------------------


2. Writing results to a `.txt` file.

In order to manage `.txt` files we are going to use the `std::ofstream` class. The documentation for this class can be found [here](https://www.cplusplus.com/reference/fstream/ofstream/).

The idea is to write the timed values of each inference iteration into a text file that can be later handeled by any software to create graphic results. In order to do this, we are going to explain the datatypes and functions that should be used to later show a simple example of how the final application could be programmed.

- **std::ofstream**: output stream class to operate on files. Objects of this class maintain a filebuf object as their internal stream buffer, which performs input/output operations on the file they are associated with (if any).

- **std::ofstream::ofstream**: constructor of the ofstream class, `ofstream();` or `explicit ofstream (const char* filename, ios_base::openmode mode = ios_base::out);`. The default constructor only creates a `std::ofstream` object without any parameters filled. With the second option, a the name of the file has to be passed to the constructor, which will create the file if it doesn't exit. The open mode default is set to `ios_base::out`, which opens the file to be written onto, erasing any previous content. `ios_base::in` opens the file in read mode and `ios_base::app` opens the file in append mode, which enables to add lines at the bottom of the file.

- **std::ofstream::open**: function that opens the file identified by the filename, associating it to the stream object, `void open (const char* filename,  ios_base::openmode mode = ios_base::out);`. The open mode specifies what the file has been opened for, being its default `ios_base::out`.

- **std::ofstream::close**: function that closes the file currently associated with the object, disasociating it from the stream, `void close()`. The function doesn't delete the object itself, therefore trying to create a new `std::ofstream` with the same name will result in triggering an error when compiling.

- **std::ofstream::operator<<**: this operator is an insertion operator, which enables writing or appending lines to the file the stream object is associated with.

In the example code, the operation will be inserted in a for loop(), as this is how it will be used for the DNN inference.

```c++
int main(void) {
  /* Create file to store a  counter */
    ofstream fs("counter_output.txt");  // The file is opened in write mode, erasing any previous content of the file if it existed
    fs.close(); // The file now closed, as we will be opening it in a different mode and inside the loop.

    for (int i = 0; i<100; i = i + 1) {
      /* Write results to file */
        fs.open("counter_output.txt", std::fstream::out | std::fstream::app); //The file is opened in write or append mode, depending if there is any content in it.
        if(!fs)   // Check if the file exists
        {
            cerr<<"Cannot open the output file."<<std::endl;
        } else{
            fs << "Counter value: " << i << ";\n";    // Write the counter value, adding a ';' at the end of the number and a carriage return character '\n'
            fs.close();
        }
    }
}
```




-------------------------------------------------------------------------------

**Run the application in the ZedBoard**

The first step is to copy the application directory to the ZedBoard. Enter the directory that contains the folder with the ZedBoard application and open a terminal. Execute the following commands.

```
sudo scp -r ./ZedBoard_Inception_v3 root@192.168.0.21:~/xilinx-dnndk-v3.1/ZedBoard/samples
```



#### TensorFlow Inception_v3
The first step to create an application for the TensorFlow inception_v4 model is to donwload the pre-trained model [here](https://www.xilinx.com/bin/public/openDownload?filename=tf_inceptionv3_imagenet_299_299_1.1.zip). The name of this model in the repository is `tf_inceptionv3_imagenet_299_299_11.45G_1.1`. This name indicates that the model uses the TensorFlow framework, `tf`, the name of the network itself, `inceptionv4`, the dataset it was trained with, `imagenet`, the size of the images it was trained with, `299x299`, the computation of the model (how many GPOS per image), `11.45G` and the version of Vitis-AI the network was trained for, `v1.1`.

In this application the target device is a ZedBoard, therefore we are using the DNNDK v3.1 rather than Vitis-AI v1.1, which won't be a problem at all.

-----------------------------------------------------------------------------

**Quantization**.

The quantization of the model requires two main steps. First of all, the pre-processing of the calibration images, due to the fact that they are not pre-processed in the frozen graph. To do this task, we create two python scripts, one with the operations that are going to take place, and another one with the definition of the functions.

```python
from inception_v3_preprocessing import *

# calib_image_dir = "../../calibration_data/imagenet_images/"
calib_image_dir = "/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_images/"
# calib_image_list = "../../calibration_data/imagenet_calib.txt"
calib_image_list = "/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_calib.txt"
calib_batch_size = 1
def calib_input(iter):
  images = []
  line = open(calib_image_list).readlines()
  for index in range(0, calib_batch_size):
    curline = line[iter * calib_batch_size + index]
    calib_image_name = curline.strip()
    source = cv2.imread(calib_image_dir + calib_image_name)
    image = cv2.resize(source, (299, 299))
    image = mean_image_subtraction(image, MEANS)
    image = normalize(image)
    images.append(image)
  return {"input": images}
```

```python
import cv2
from sklearn import preprocessing

_R_MEAN = 0
_G_MEAN = 0
_B_MEAN = 0

MEANS = [_B_MEAN,_G_MEAN,_R_MEAN]

def mean_image_subtraction(image, means):
  B, G, R = cv2.split(image)
  B = B - means[0]
  G = G - means[1]
  R = R - means[2]
  image = cv2.merge([R, G, B])
  return image

def central_crop(image, crop_height, crop_width):
  image_height = image.shape[0]
  image_width = image.shape[1]

  offset_height = (image_height - crop_height) // 2
  offset_width = (image_width - crop_width) // 2
/* Initialize and self test the private timer of Cortex-A9 */
    TMRConfigPtr = XScuTimer_LookupConfig(TIMER_DEVICE_ID);
    XScuTimer_CfgInitialize(&Timer, TMRConfigPtr,TMRConfigPtr->BaseAddr);
    XScuTimer_SelfTest(&Timer);
  return image[offset_height:offset_height + crop_height, offset_width:
               offset_width + crop_width]

def normalize(image):
  image=image/256.0
  image=image-0.5
  image=image*2
  return image
```

For this pre-processing task the images are going to be resized with the `cv2.resize` function from `OpenCV`. This operation makes sure all input images are `299x299` pixels. After this operation, mean substraction and normalization is applied to convert the images to `RGB` format and to make sure all the image layer values are in the 0 to 1 range.

Once the pre-processing script is ready, a quantization script is going to be created, `decent_q.sh`. It is important to make sure the input and ouput node names are correctly indicated. To check these names, enter the inception_v4 directory downloaded from the model-zoo repository, enter the float folder and execute the following command.

```
cd float

decent_q inspect --input_frozen_graph inception_v3.pb
```

One possibility for both the input and the output node is found.

```
Found 1 possible inputs: (name=input, type=float(1), shape=[?,299,299,3])
Found 1 possible outputs: (name=InceptionV3/Predictions/Reshape_1, op=Reshape)
```

With this information, create the quantization script, making sure you input the correct image sizes, node names and frozen graph input.

```
decent_q quantize \
  --input_frozen_graph ./float/inception_v3.pb \
  --input_nodes input \
  --input_shapes ?,299,299,3 \
  --output_nodes InceptionV3/Predictions/Reshape_1 \
  --input_fn inception_v3_input_fn.calib_input \
  --method 1 \
  --gpu 0 \
  --calib_iter 100 \
```

Run the quantization script, `sh decent_q.sh`, which should print this output if properly executed.

```
INFO: Checking Float Graph...
INFO: Float Graph Check Done.
INFO: Calibrating for 100 iterations...
100% (100 of 100) |######################| Elapsed Time: 0:01:21 Time:  0:01:21
INFO: Calibration Done.
INFO: Generating Deploy Model...
[DEPLOY WARNING] Node InceptionV3/Predictions/Reshape_1(Type: Reshape) is not quantized and cannot be deployed to DPU,because it has unquantized input node: InceptionV3/Predictions/Softmax. Please deploy it on CPU.
INFO: Deploy Model Generated.
********************* Quantization Summary *********************      
INFO: Output:       
  quantize_eval_model: ./quantize_results/quantize_eval_model.pb       
  deploy_model: ./quantize_results/deploy_model.pb
```

Once the quantization model has been correctly created, we are going to evaluate both the frozen and quantized models and compare the loss in accuracy. To do this we use the evaluation script from section [TensorFlow model](#tensorflow-model), subsection 4, Output and Evaluation. Copy the code to a python script in your inception_v4 model directory, and make sure the input_fn.py script call within the code has the correct name, which in this case should be `inception_v3_input_fn.py`, rather than `inception_v1_input_fn.py`. Now, add to the beggining of your `inception_v3_input_fn.py` the following code needed for the evaluation.

```python
from inception_v3_preprocessing import *

def eval_input(iter, eval_image_dir, eval_image_list, class_num, eval_batch_size):
  images = []
  labels = []
  line = open(eval_image_list).readlines()
  for index in range(0, eval_batch_size):
    curline = line[iter * eval_batch_size + index]
    [image_name, label_id] = curline.split(' ')
    image = cv2.imread(eval_image_dir + image_name)
    image = cv2.resize(image, (299, 299))
    image = mean_image_subtraction(image, MEANS)
    image = normalize(image)
    images.append(image)
    labels.append(int(label_id) + 1)
  lb = preprocessing.LabelBinarizer()
  lb.fit(range(0, class_num))
  labels = lb.transform(labels)
  return {"input": images, "labels": labels}

# calib_image_dir = "../../calibration_data/imagenet_images/"
...

```

You are now ready to call the evaluation of the frozen graph with the following script.

```
#!/bin/sh

set -e

# Please set your imagenet validation dataset path here,
IMAGE_DIR=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_images/
IMAGE_LIST=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/val.txt

# Please set your batch size settings here, #IMAGES = VAL_BATCHES * BATCH_SIZE
# Commonly there are 5w image in total for imagenet validation dataset
EVAL_BATCHES=10		#1000
BATCH_SIZE=50

python inception_v3_eval.py \
  --input_frozen_graph float/inception_v3.pb \
  --input_node input \
  --output_node InceptionV3/Predictions/Reshape_1 \
  --eval_batches $EVAL_BATCHES \
  --batch_size $BATCH_SIZE \
  --eval_image_dir $IMAGE_DIR \
  --eval_image_list $IMAGE_LIST \
  --gpu 0
```

You can copy the avobe code and save it wiht the extension `.sh` and run it with the command `sh <name>.sh` with the `decent` environment activated. The result should be the following.

```
Start Evaluation for 10 Batches...
100% (10 of 10) |########################| Elapsed Time: 0:00:30 Time:  0:00:30
Accuracy: Top1: 0.7519999980926514, Top5: 0.9380000054836273
```

Now, repeat the same proccess -for the quantization model.

```
#!/bin/sh

set -e

# Please set your imagenet validation dataset path here,
IMAGE_DIR=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_images/
IMAGE_LIST=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/val.txt

# Please set your batch size settings here, #IMAGES = VAL_BATCHES * BATCH_SIZE
# Commonly there are 5w image in total for imagenet validation dataset
EVAL_BATCHES=10		#1000
BATCH_SIZE=50

python inception_v3_eval.py \
  --input_frozen_graph quantize_results/quantize_eval_model.pb \
  --input_node input \
  --output_node InceptionV3/Predictions/Reshape_1 \
  --eval_batches $EVAL_BATCHES \
  --batch_size $BATCH_SIZE \
  --eval_image_dir $IMAGE_DIR \
  --eval_image_list $IMAGE_LIST \
  --gpu 0
```

The result of the evalutaion should be similar to this one.

```
Start Evaluation for 10 Batches...
100% (10 of 10) |########################| Elapsed Time: 0:01:13 Time:  0:01:13
Accuracy: Top1: 0.7440000057220459, Top5: 0.9340000033378602
```

|Accuracy|Frozen Graph      |Quantized Graph   |
|--------|------------------|------------------|
|Top1    |0.7519999980926514|0.7440000057220459|
|Top5    |0.9380000054836273|0.9340000033378602|

-----------------------------------------------------------------------------

**Compilation**.

The compilation process is performed with the DNNC tool, for which we create the following script.

```
##!/usr/bin/env bash

net="inception_v3"
CPU_ARCH="arm32"
DNNC_MODE="debug"
dnndk_board="ZedBoard"
dnndk_dcf="ZedBoard.dcf"

echo "Compiling Network ${net}"

# Work space directory
work_dir=$(pwd)

# Path of tensorflow quantization model
model_dir=${work_dir}/quantize_results
# Output directory
output_dir="dnnc_output"

tf_model=${model_dir}/deploy_model.pb

DNNC=dnnc

# Get DNNDK config info
if [ ! -f /etc/dnndk.conf ]; then
    echo "Error: Cannot find /etc/dnndk.conf"
    exit 1
else
    tmp=$(grep "DNNDK_VERSION=" /etc/dnndk.conf)
    dnndk_version=${tmp#DNNDK_VERSION=}
    dnndk_version=${dnndk_version#v}
    echo "DNNDK      : $dnndk_version"
    echo "Board Name : $dnndk_board"
    echo "DCF file   : $dnndk_dcf"
fi

if [ ! -d "$model_dir" ]; then
    echo "Can not found directory of $model_dir"
    exit 1
fi

[ -d "$output_dir" ] || mkdir "$output_dir"

echo "CPU Arch   : $CPU_ARCH"
echo "DNNC Mode  : $DNNC_MODE"
echo "$(dnnc --version)"
$DNNC   --parser=tensorflow                         \
       --frozen_pb=${tf_model}                     \
       --output_dir=${output_dir}                  \
       --dcf=${dnndk_dcf}                          \
       --mode=${DNNC_MODE}                         \
       --cpu_arch=${CPU_ARCH}                      \
       --net_name=${net}
```

When creating a ZedBoard application it is important to make sure the CPU Arch selected is `arm32`, otherwise the DPU model won't work. It is also important to specify where is your board `.dcf` file located. If you are using the Petalinux Xilinx image for ZedBoard, that can be donwloaded [here](https://www.xilinx.com/products/design-tools/ai-inference/ai-developer-hub.html#edge), you'll find this file in the `<dnndk_package_v3.1_directory>/host_x86/dcf/ZedBoard.dcf`. If you have a custom project, you can generate the `.dcf` file with the `DLet` tool explained in section [TensorFlow model](#tensorflow-model), subsection `Network Compilation >> 1. DLet`.

```
Compiling Network inception_v3
DNNDK      : 3.1
Board Name : ZedBoard
DCF file   : ../dcf/custom_zedboard.dcf
CPU Arch   : arm32
DNNC Mode  : debug
dnnc version v3.00
DPU Target : v1.4.0
Build Label: Aug  9 2019 05:23:25
Copyright @2019 Xilinx Inc. All Rights Reserved.

[DNNC][Warning] layer [InceptionV3_Logits_SpatialSqueeze] (type: Squeeze) is not supported in DPU, deploy it in CPU instead.
[DNNC][Warning] layer [InceptionV3_Predictions_Softmax] (type: Softmax) is not supported in DPU, deploy it in CPU instead.

DNNC Kernel topology "inception_v3_kernel_graph.jpg" for network "inception_v3"
DNNC kernel list info for network "inception_v3"
                               Kernel ID : Name
                                       0 : inception_v3_0
                                       1 : inception_v3_1

                             Kernel Name : inception_v3_0
--------------------------------------------------------------------------------
                             Kernel Type : DPUKernel
                               Code Size : 0.61MB
                              Param Size : 22.72MB
                           Workload MACs : 11426.44MOPS
                         IO Memory Space : 1.67MB
                              Mean Value : 0, 0, 0,
                              Node Count : 121
                            Tensor Count : 131
                    Input Node(s)(H*W*C)
InceptionV3_InceptionV3_Conv2d_1a_3x3_Conv2D(0) : 299*299*3
                   Output Node(s)(H*W*C)
InceptionV3_Logits_Conv2d_1c_1x1_Conv2D(0) : 1*1*1001


                             Kernel Name : inception_v3_1
--------------------------------------------------------------------------------
                             Kernel Type : CPUKernel
                    Input Node(s)(H*W*C)
       InceptionV3_Logits_SpatialSqueeze : 1*1*1001
                   Output Node(s)(H*W*C)
         InceptionV3_Predictions_Softmax : 1*1*1001
```

With this output we now know the name of the input and output boundary nodes of the DPU (`InceptionV3_InceptionV3_Conv2d_1a_3x3_Conv2D` and `InceptionV3_Logits_Conv2d_1c_1x1_Conv2D` respecively), which we need to comunicate the ZedBoard's CPU with the DPU, the name of the DPU kernel(`inception_v3_0`) and the layers that are not supported by the DPU which have to be included in the CPU kernel (`softmax layer`).

-------------------------------------------------------------------------------

**Programming the application**.


1. Timer to measure DPU and CPU processing time.

The timers of both Cortex-A9 processors are clocked at 1/2 the CPU frequency `CPU_3x2x`. Both processors have each one 32-bit timer, and they also share a 64-bit one.

The equation to select the prescaler of all the processor timers is the following:

`((PRESCALER_value + 1)*(Load_value + 1))/PERIPHCLK`

The equation gives the interval value for a given prescaler, being PERIPHCLK the CPU clock and Load_value the value you have to load into the clock register in order to stablish the required timing.

If CPU clock has been set to 6:2:1, the frequency is 400 MHz, while if the CPU is set to 4:2:1, the frequency is 300 MHz.

This means that `PERIPHCLK = 200 MHz` in the case of the Vivado project presented in this guide. For this application, we are going to create a timer that counts up to 1 second, whith as much precission as possible, as the time we want to count shouldn't ever surpass half a second.

We are therefore going to use the Global timer, as it is 64-bit. Withoug a prescaler, the maximum time we can count is calculated as follows:

`max_time_no_prescaler = ((0 + 1)*(2^32 + 1))/200000000 = 21.47 sec.`

This means that we can set the prescaler to 0 as we can count more than enough time. Anyways, the DPU has a timer with a precision of one microsecond to measure the execution time of the layers ran by the DPU, therefore, the CPU timer is going to be set to the same precission. We want to know the prescale value needed when so that each time the counter is incremented, the time passed is `counted_time = 1 us`.

```
counted_time = ((Prescaler + 1)*(Load_value + 1))/PERIPHCLK

Prescaler = [(counted_time*PERIPHCLK)/(Load_value + 1)] - 1

Prescaler = [( 1us * 200MHz)/(0 + 1)] - 1 = 199
```

If we set a prescaler equal to 199, each time the timer counter is decreased, one us has passed.

The timer is going to be handled with the [xscutimer.h](https://xilinx.github.io/embeddedsw.github.io/scutimer/doc/html/api/xscutimer_8h.html) library. There is several datatypes and functions that are necessary to use this library, which are now detailed.

- **XScuTimer**: it is a driver instance data. It is necessary by the user to allocate a variable of this type for every timer device in the system. The API functions of the variable have a pointer of this variable as an argument. The variable can be declared with the `static` keyword asure the memory space allocated for the variable lasts the lifetime of the program.

- **XScuTimer_Config**: struct datatype that contains information of the timer device. The device unique ID, stored as `u16` and its BaseAddr, stored as `u32`.

-**XScuTimer_LookupConfig(u16 DeviceID)**: Looks up the device configuration based on the unique device ID. The function returns a pointer to the configuration table entry corresponding to the given device ID, or NULL if no match is found.

- **XScuTimer_CfgInitialize(XScuTimer *InstancePtr, XScuTimer_Config *ConfigPtr, u32 EffectiveAddress)**: initialices a timer driver or instance. This function has to be called before the driver is called by other functions. The first parameter is a pointer to a `XScuTimer` object, the second a pointer to the configuration structure and the last one the address of the timer, which is a part of the previous structure. Returns "XST_SUCCESS" if initialization was successful or "XST_DEVICE_IS_STARTED" if the device has already been started.

- **XScuTimer_SelfTest(XScuTimer *InstancePtr)**: Runs a self test on the timer. This test clears the timer enable bit in the control register, writes to the timer load register and verifies the value read back matches the value written and restores the control register and the timer load register. It takes in a pointer to a XScuTimer object as an argument and returns a "XST_SUCCESS" if the test was successful or "XST_FAILURE" if it wasn't.

- **XScuTimer_SetPrescaler(XScuTimer *InstancePtr, u8 PrescalerValue)**: Function that sets the 8-bit prescaler to the timer control register. It's arguments are an instance to the a XScuTimer instance and the prescaler value.

- **XScuTimer_LoadTimer(InstancePtr, Value)**: Write to the timer load register. This also updates the timer counter register with the new value. In fact, if manually programed, unless it is neccesary to use the autoreload mode, it is not neccessary to use the load register, and the starting value can directly be loaded to the counter register. Takes as arguments a pointer to the XScuTimer instance and the value that is going to be loaded, typically in hexadecimal format (TIMER_LOAD_VALUE in the example code).

- **XScuTimer_Start**: starts the timer and has no return value.

- **XScuTimer_Stop**: stops the timer and has no return value.

- **XScuTimer_GetCounterValue(XScuTimer *InstancePtr)**: Returns the current timer counter register value, taking as an argument an instance of `XScuTimer`.

An example code is shown now, stablishing a timer for which each counter decrement is 1 us.


```c++
#include xscutimer.h

/* Timer */
#define TIMER_LOAD_VALUE    "0xFFFFFFFF"
#define TIMER_DEVICE_ID		XPAR_XSCUTIMER_0_DEVICE_ID

static XScuTimer Timer;



void timer_manager(int mode, unsigned long &time_stop) {

  switch (mode) {
    case 0 :  //timer start
      //set prescaler if needed here
      XScuTimer_LoadTimer(&Timer, TIMER_LOAD_VALUE);
      XScuTimer_Start(&Timer);
      break;
    case 1 :
      XScuTimer_Stop(&Timer);
      time_stop = XScuTimer_GetConunterValue(&Timer);
      break;
  }
}

counted_time(unsigned long &time_stop, uint8_t &prescaler) {
  unsigned long time_start = 0xFFFFFFFF;
  unsigned long time_value = time_start - time_stop + 1;
  cout << "\nInference execution time = " << time_value << " us".

}



int main(void) {
  XScuTimer_Config *TMRconfigPtr;
  uint8_t prescaler = 199;

  /* Initialize and self test the private timer of Cortex-A9 */
  TMRConfigPtr = XScuTimer_LookupConfig(TIMER_DEVICE_ID);
  XScuTimer_CfgInitialize(&Timer, TMRConfigPtr,TMRConfigPtr->BaseAddr);
  XScuTimer_SelfTest(&Timer);
  XScuTimer_SetPrescaler(&Timer, prescaler);

  unsigned long stop_value;
  timer_manager(0, stop_value); // start timer
  timer_manager(1, stop_value); // stop timer
  counted_time(stop_value, prescaler);

}
```

-----------------------------------------


2. Writing results to a `.txt` file.

In order to manage `.txt` files we are going to use the `std::ofstream` class. The documentation for this class can be found [here](https://www.cplusplus.com/reference/fstream/ofstream/).

The idea is to write the timed values of each inference iteration into a text file that can be later handeled by any software to create graphic results. In order to do this, we are going to explain the datatypes and functions that should be used to later show a simple example of how the final application could be programmed.

- **std::ofstream**: output stream class to operate on files. Objects of this class maintain a filebuf object as their internal stream buffer, which performs input/output operations on the file they are associated with (if any).

- **std::ofstream::ofstream**: constructor of the ofstream class, `ofstream();` or `explicit ofstream (const char* filename, ios_base::openmode mode = ios_base::out);`. The default constructor only creates a `std::ofstream` object without any parameters filled. With the second option, a the name of the file has to be passed to the constructor, which will create the file if it doesn't exit. The open mode default is set to `ios_base::out`, which opens the file to be written onto, erasing any previous content. `ios_base::in` opens the file in read mode and `ios_base::app` opens the file in append mode, which enables to add lines at the bottom of the file.

- **std::ofstream::open**: function that opens the file identified by the filename, associating it to the stream object, `void open (const char* filename,  ios_base::openmode mode = ios_base::out);`. The open mode specifies what the file has been opened for, being its default `ios_base::out`.

- **std::ofstream::close**: function that closes the file currently associated with the object, disasociating it from the stream, `void close()`. The function doesn't delete the object itself, therefore trying to create a new `std::ofstream` with the same name will result in triggering an error when compiling.

- **std::ofstream::operator<<**: this operator is an insertion operator, which enables writing or appending lines to the file the stream object is associated with.

In the example code, the operation will be inserted in a for loop(), as this is how it will be used for the DNN inference.

```c++
int main(void) {
  /* Create file to store a  counter */
    ofstream fs("counter_output.txt");  // The file is opened in write mode, erasing any previous content of the file if it existed
    fs.close(); // The file now closed, as we will be opening it in a different mode and inside the loop.

    for (int i = 0; i<100; i = i + 1) {
      /* Write results to file */
        fs.open("counter_output.txt", std::fstream::out | std::fstream::app); //The file is opened in write or append mode, depending if there is any content in it.
        if(!fs)   // Check if the file exists
        {
            cerr<<"Cannot open the output file."<<std::endl;
        } else{
            fs << "Counter value: " << i << ";\n";    // Write the counter value, adding a ';' at the end of the number and a carriage return character '\n'
            fs.close();
        }
    }
}
```




-------------------------------------------------------------------------------

**Run the application in the ZedBoard**

The first step is to copy the application directory to the ZedBoard. Enter the directory that contains the folder with the ZedBoard application and open a terminal. Execute the following commands.

```
sudo scp -r ./ZedBoard_Inception_v3 root@192.168.0.21:~/xilinx-dnndk-v3.1/ZedBoard/samples
```







#### TensorFlow Mobilenet_v1
The first step to create an application for the TensorFlow mobilenet_v1_1.0 model is to donwload the pre-trained model [here](https://www.xilinx.com/bin/public/openDownload?filename=tf_mobilenetv1_1.0_imagenet_224_224_1.1.zip). The name of this model in the repository is `tf_mobilenetv1_1.0_imagenet_224_224_1.14G_1.1`. This name indicates that the model uses the TensorFlow framework, `tf`, the name of the network itself, `mobilenetv1_1.0`, the dataset it was trained with, `imagenet`, the size of the images it was trained with, `224x224`, the computation of the model (how many GPOS per image), `1.14G` and the version of Vitis-AI the network was trained for, `v1.1`.

In this application the target device is a ZedBoard, therefore we are using the DNNDK v3.1 rather than Vitis-AI v1.1, which won't be a problem at all.

-----------------------------------------------------------------------------

**Quantization**.

The quantization of the model requires two main steps. First of all, the pre-processing of the calibration images, due to the fact that they are not pre-processed in the frozen graph. To do this task, we create two python scripts, one with the operations that are going to take place, and another one with the definition of the functions.

```python
from mobilenet_v1_preprocessing import *

# calib_image_dir = "../../calibration_data/imagenet_images/"
calib_image_dir = "/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_images/"
# calib_image_list = "../../calibration_data/imagenet_calib.txt"
calib_image_list = "/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_calib.txt"
calib_batch_size = 1
def calib_input(iter):
  images = []
  line = open(calib_image_list).readlines()
  for index in range(0, calib_batch_size):
    curline = line[iter * calib_batch_size + index]
    calib_image_name = curline.strip()
    source = cv2.imread(calib_image_dir + calib_image_name)
    image = cv2.resize(source, (224, 224))
    image = mean_image_subtraction(image, MEANS)
    image = normalize(image)
    images.append(image)
  return {"input": images}
```

```python
import cv2
from sklearn import preprocessing

_R_MEAN = 0
_G_MEAN = 0
_B_MEAN = 0

MEANS = [_B_MEAN,_G_MEAN,_R_MEAN]

def mean_image_subtraction(image, means):
  B, G, R = cv2.split(image)
  B = B - means[0]
  G = G - means[1]
  R = R - means[2]
  image = cv2.merge([R, G, B])
  return image

def central_crop(image, crop_height, crop_width):
  image_height = image.shape[0]
  image_width = image.shape[1]

  offset_height = (image_height - crop_height) // 2
  offset_width = (image_width - crop_width) // 2

  return image[offset_height:offset_height + crop_height, offset_width:
               offset_width + crop_width]

def normalize(image):
  image=image/256.0
  image=image-0.5
  image=image*2
  return image
```

For this pre-processing task the images are going to be resized with the `cv2.resize` function from `OpenCV`. This operation makes sure all input images are `224x224` pixels. After this operation, mean substraction and normalization is applied to convert the images to `RGB` format and to make sure all the image layer values are in the 0 to 1 range.

Once the pre-processing script is ready, a quantization script is going to be created, `decent_q.sh`. It is important to make sure the input and ouput node names are correctly indicated. To check these names, enter the inception_v4 directory downloaded from the model-zoo repository, enter the float folder and execute the following command.

```
cd float

decent_q inspect --input_frozen_graph mobilenet_v1_1.0_224.pb
```

One possibility for both the input and the output node is found.

```
Found 1 possible inputs: (name=input, type=float(1), shape=[?,224,224,3])
Found 1 possible outputs: (name=MobilenetV1/Predictions/Reshape_1, op=Reshape)
```

With this information, create the quantization script, making sure you input the correct image sizes, node names and frozen graph input.

```
decent_q quantize \
  --input_frozen_graph ./float/mobilenet_v1_1.0_224.pb \
  --input_nodes input \
  --input_shapes ?,224,224,3 \
  --output_nodes MobilenetV1/Predictions/Reshape_1 \
  --input_fn mobilenet_v1_input_fn.calib_input \
  --method 1 \
  --gpu 0 \
  --calib_iter 100 \
```

Run the quantization script, `sh decent_q.sh`, which should print this output if properly executed.

```
INFO: Checking Float Graph...
INFO: Float Graph Check Done.
INFO: Calibrating for 100 iterations...
100% (100 of 100) |###########################################| Elapsed Time: 0:00:43 Time:  0:00:43
INFO: Calibration Done.
INFO: Generating Deploy Model...
[DEPLOY WARNING] Node MobilenetV1/Predictions/Reshape_1(Type: Reshape) is not quantized and cannot be deployed to DPU,because it has unquantized input node: MobilenetV1/Predictions/Softmax. Please deploy it on CPU.
INFO: Deploy Model Generated.
********************* Quantization Summary *********************      
INFO: Output:       
  quantize_eval_model: ./quantize_results/quantize_eval_model.pb       
  deploy_model: ./quantize_results/deploy_model.pb
```

Once the quantization model has been correctly created, we are going to evaluate both the frozen and quantized models and compare the loss in accuracy. To do this we use the evaluation script from section [TensorFlow model](#tensorflow-model), subsection 4, Output and Evaluation. Copy the code to a python script in your inception_v4 model directory, and make sure the input_fn.py script call within the code has the correct name, which in this case should be `mobilenet_v1_input_fn.py`, rather than `inception_v1_input_fn.py`. Now, add to the beggining of your `mobilenet_v1_input_fn.py` the following code needed for the evaluation.

```python
from mobilenet_v1_preprocessing import *

def eval_input(iter, eval_image_dir, eval_image_list, class_num, eval_batch_size):
  images = []
  labels = []
  line = open(eval_image_list).readlines()
  for index in range(0, eval_batch_size):
    curline = line[iter * eval_batch_size + index]
    [image_name, label_id] = curline.split(' ')
    image = cv2.imread(eval_image_dir + image_name)
    image = cv2.resize(image, (224, 224))
    image = mean_image_subtraction(image, MEANS)
    image = normalize(image)
    images.append(image)
    labels.append(int(label_id) + 1)
  lb = preprocessing.LabelBinarizer()
  lb.fit(range(0, class_num))
  labels = lb.transform(labels)
  return {"input": images, "labels": labels}

# calib_image_dir = "../../calibration_data/imagenet_images/"
...

```

You are now ready to call the evaluation of the frozen graph with the following script.

```
#!/bin/sh

set -e

# Please set your imagenet validation dataset path here,
IMAGE_DIR=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_images/
IMAGE_LIST=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/val.txt

# Please set your batch size settings here, #IMAGES = VAL_BATCHES * BATCH_SIZE
# Commonly there are 5w image in total for imagenet validation dataset
EVAL_BATCHES=10		#1000
BATCH_SIZE=50

python mobilenet_v1_eval.py \
  --input_frozen_graph float/mobilenet_v1_1.0_224.pb \
  --input_node input \
  --output_node MobilenetV1/Predictions/Reshape_1 \
  --eval_batches $EVAL_BATCHES \
  --batch_size $BATCH_SIZE \
  --eval_image_dir $IMAGE_DIR \
  --eval_image_list $IMAGE_LIST \
  --gpu 0
```

You can copy the avobe code and save it wiht the extension `.sh` and run it with the command `sh <name>.sh` with the `decent` environment activated. The result should be the following.

```
Start Evaluation for 10 Batches...
100% (10 of 10) |#############################################| Elapsed Time: 0:00:24 Time:  0:00:24
Accuracy: Top1: 0.642000013589859, Top5: 0.8519999861717225
```

Now, repeat the same proccess -for the quantization model.

```
#!/bin/sh

set -e

# Please set your imagenet validation dataset path here,
IMAGE_DIR=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_images/
IMAGE_LIST=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/val.txt

# Please set your batch size settings here, #IMAGES = VAL_BATCHES * BATCH_SIZE
# Commonly there are 5w image in total for imagenet validation dataset
EVAL_BATCHES=10		#1000
BATCH_SIZE=50

python mobilenet_v1_eval.py \
  --input_frozen_graph quantize_results/quantize_eval_model.pb \
  --input_node input \
  --output_node MobilenetV1/Predictions/Reshape_1 \
  --eval_batches $EVAL_BATCHES \
  --batch_size $BATCH_SIZE \
  --eval_image_dir $IMAGE_DIR \
  --eval_image_list $IMAGE_LIST \
  --gpu 0
```

The result of the evalutaion should be similar to this one.

```
Start Evaluation for 10 Batches...
100% (10 of 10) |#############################################| Elapsed Time: 0:00:38 Time:  0:00:38
Accuracy: Top1: 0.013999999687075614, Top5: 0.06199999935925007
```

|Accuracy|Frozen Graph     |Quantized Graph    |
|--------|-----------------|-------------------|
|Top1    |0.642000013589859|0.01399999968707561|
|Top5    |0.851999986171723|0.06199999935925007|



There is a problem with the image preprocesing that has produced a great decrease in accuracy.

-----------------------------------------------------------------------------

**Compilation**.

The compilation process is performed with the DNNC tool, for which we create the following script.

```
##!/usr/bin/env bash

net="mobilenet_v1"
CPU_ARCH="arm32"
DNNC_MODE="debug"
dnndk_board="ZedBoard"
dnndk_dcf="../dcf/dpu-05302000-302000-202005302000-2000-00.dcf"

echo "Compiling Network ${net}"

# Work space directory
work_dir=$(pwd)

# Path of tensorflow quantization model
model_dir=${work_dir}/quantize_results
# Output directory
output_dir="dnnc_output"

tf_model=${model_dir}/deploy_model.pb

DNNC=dnnc

# Get DNNDK config info
if [ ! -f /etc/dnndk.conf ]; then
    echo "Error: Cannot find /etc/dnndk.conf"
    exit 1
else
    tmp=$(grep "DNNDK_VERSION=" /etc/dnndk.conf)
    dnndk_version=${tmp#DNNDK_VERSION=}
    dnndk_version=${dnndk_version#v}
    echo "DNNDK      : $dnndk_version"
    echo "Board Name : $dnndk_board"
    echo "DCF file   : $dnndk_dcf"
fi

if [ ! -d "$model_dir" ]; then
    echo "Can not found directory of $model_dir"
    exit 1
fi

[ -d "$output_dir" ] || mkdir "$output_dir"

echo "CPU Arch   : $CPU_ARCH"
echo "DNNC Mode  : $DNNC_MODE"
echo "$(dnnc --version)"
$DNNC   --parser=tensorflow                         \
       --frozen_pb=${tf_model}                     \
       --output_dir=${output_dir}                  \
       --dcf=${dnndk_dcf}                          \
       --mode=${DNNC_MODE}                         \
       --cpu_arch=${CPU_ARCH}                      \
       --net_name=${net}
```

When creating a ZedBoard application it is important to make sure the CPU Arch selected is `arm32`, otherwise the DPU model won't work. It is also important to specify where is your board `.dcf` file located. If you are using the Petalinux Xilinx image for ZedBoard, that can be donwloaded [here](https://www.xilinx.com/products/design-tools/ai-inference/ai-developer-hub.html#edge), you'll find this file in the `<dnndk_package_v3.1_directory>/host_x86/dcf/ZedBoard.dcf`. If you have a custom project, you can generate the `.dcf` file with the `DLet` tool explained in section [TensorFlow model](#tensorflow-model), subsection `Network Compilation >> 1. DLet`.

I now re-name the file to `custom_zedboard.dcf`, and execute the DNNC tool.

Now you can run the compilation script, which should have the following output:

```
Compiling Network mobilenet_v1
DNNDK      : 3.1
Board Name : ZedBoard
DCF file   : ../dcf/custom_zedboard.dcf
CPU Arch   : arm32
DNNC Mode  : debug
dnnc version v3.00
DPU Target : v1.4.0
Build Label: Aug  9 2019 05:23:25
Copyright @2019 Xilinx Inc. All Rights Reserved.

[DNNC][Warning] layer [MobilenetV1_Logits_SpatialSqueeze] (type: Squeeze) is not supported in DPU, deploy it in CPU instead.
[DNNC][Warning] layer [MobilenetV1_Predictions_Softmax] (type: Softmax) is not supported in DPU, deploy it in CPU instead.

DNNC Kernel topology "mobilenet_v1_kernel_graph.jpg" for network "mobilenet_v1"
DNNC kernel list info for network "mobilenet_v1"
                               Kernel ID : Name
                                       0 : mobilenet_v1_0
                                       1 : mobilenet_v1_1

                             Kernel Name : mobilenet_v1_0
--------------------------------------------------------------------------------
                             Kernel Type : DPUKernel
                               Code Size : 0.22MB
                              Param Size : 4.03MB
                           Workload MACs : 1137.48MOPS
                         IO Memory Space : 0.72MB
                              Mean Value : 0, 0, 0,
                              Node Count : 15
                            Tensor Count : 16
                    Input Node(s)(H*W*C)
MobilenetV1_MobilenetV1_Conv2d_0_Conv2D(0) : 224*224*3
                   Output Node(s)(H*W*C)
MobilenetV1_Logits_Conv2d_1c_1x1_Conv2D(0) : 1*1*1001


                             Kernel Name : mobilenet_v1_1
--------------------------------------------------------------------------------
                             Kernel Type : CPUKernel
                    Input Node(s)(H*W*C)
       MobilenetV1_Logits_SpatialSqueeze : 1*1*1001
                   Output Node(s)(H*W*C)
         MobilenetV1_Predictions_Softmax : 1*1*1001
```






Five results for `tf_mobilenetv1_1.0`.

```
DPU Task Execution time: 19458us

DPU Task Execution time: 19459us

DPU Task Execution time: 19457us

DPU Task Execution time: 19458us

DPU Task Execution time: 19465us
```










#### TensorFlow Mobilenet_v2
The first step to create an application for the TensorFlow mobilenet_v1_1.4 model is to donwload the pre-trained model [here](https://www.xilinx.com/bin/public/openDownload?filename=tf_mobilenetv2_1.4_imagenet_224_224_1.1.zip). The name of this model in the repository is `tf_mobilenetv2_1.4_imagenet_224_224_1.16G_1.1`. This name indicates that the model uses the TensorFlow framework, `tf`, the name of the network itself, `mobilenetv2_1.4`, the dataset it was trained with, `imagenet`, the size of the images it was trained with, `224x224`, the computation of the model (how many GPOS per image), `1.16G` and the version of Vitis-AI the network was trained for, `v1.1`.

In this application the target device is a ZedBoard, therefore we are using the DNNDK v3.1 rather than Vitis-AI v1.1, which won't be a problem at all.

-----------------------------------------------------------------------------

**Quantization**.

The quantization of the model requires two main steps. First of all, the pre-processing of the calibration images, due to the fact that they are not pre-processed in the frozen graph. To do this task, we create two python scripts, one with the operations that are going to take place, and another one with the definition of the functions.

```python
from mobilenet_v2_preprocessing import *

# calib_image_dir = "../../calibration_data/imagenet_images/"
calib_image_dir = "/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_images/"
# calib_image_list = "../../calibration_data/imagenet_calib.txt"
calib_image_list = "/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_calib.txt"
calib_batch_size = 1
def calib_input(iter):
  images = []
  line = open(calib_image_list).readlines()
  for index in range(0, calib_batch_size):
    curline = line[iter * calib_batch_size + index]
    calib_image_name = curline.strip()
    source = cv2.imread(calib_image_dir + calib_image_name)
    image = cv2.resize(source, (224, 224))
    image = mean_image_subtraction(image)
    image = normalize(image)
    images.append(image)
  return {"input": images}
```

```python
import cv2
from sklearn import preprocessing

def mean_image_subtraction(image):
  B, G, R = cv2.split(image)
  image = cv2.merge([R, G, B])
  return image

def normalize(image):
  image=image/256.0
  return image
```

For this pre-processing task the images are going to be resized with the `cv2.resize` function from `OpenCV`. This operation makes sure all input images are `224x224` pixels. After this operation, mean substraction and normalization is applied to convert the images to `RGB` format and to make sure all the image layer values are in the 0 to 1 range.

Once the pre-processing script is ready, a quantization script is going to be created, `decent_q.sh`. It is important to make sure the input and ouput node names are correctly indicated. To check these names, enter the inception_v4 directory downloaded from the model-zoo repository, enter the float folder and execute the following command.

```
$ cd float

$ decent_q inspect --input_frozen_graph mobilenet_v2_1.4_224.pb
```

One possibility for both the input and the output node is found.

```
Found 1 possible inputs: (name=input, type=float(1), shape=[?,224,224,3])
Found 1 possible outputs: (name=MobilenetV2/Predictions/Reshape_1, op=Reshape)
```

With this information, create the quantization script, making sure you input the correct image sizes, node names and frozen graph input.

```
decent_q quantize \
  --input_frozen_graph ./float/mobilenet_v2_1.4_224.pb \
  --input_nodes input \
  --input_shapes ?,224,224,3 \
  --output_nodes MobilenetV2/Predictions/Reshape_1 \
  --input_fn mobilenet_v2_input_fn.calib_input \
  --method 1 \
  --gpu 0 \
  --calib_iter 100 \
```

Run the quantization script, `sh decent_q.sh`, which should print this output if properly executed.

```
INFO: Checking Float Graph...
INFO: Float Graph Check Done.
INFO: Calibrating for 100 iterations...
100% (100 of 100) |######################| Elapsed Time: 0:01:36 Time:  0:01:36
INFO: Calibration Done.
INFO: Generating Deploy Model...
[DEPLOY WARNING] Node MobilenetV2/Predictions/Reshape_1(Type: Reshape) is not quantized and cannot be deployed to DPU,because it has unquantized input node: MobilenetV2/Predictions/Softmax. Please deploy it on CPU.
INFO: Deploy Model Generated.
********************* Quantization Summary *********************      
INFO: Output:       
  quantize_eval_model: ./quantize_results/quantize_eval_model.pb       
  deploy_model: ./quantize_results/deploy_model.pb
```

Once the quantization model has been correctly created, we are going to evaluate both the frozen and quantized models and compare the loss in accuracy. To do this we use the evaluation script from section [TensorFlow model](#tensorflow-model), subsection 4, Output and Evaluation. Copy the code to a python script in your inception_v4 model directory, and make sure the input_fn.py script call within the code has the correct name, which in this case should be `mobilenet_v1_input_fn.py`, rather than `inception_v1_input_fn.py`. Now, add to the beggining of your `mobilenet_v1_input_fn.py` the following code needed for the evaluation.

```python
from mobilenet_v2_preprocessing import *

def eval_input(iter, eval_image_dir, eval_image_list, class_num, eval_batch_size):
  images = []
  labels = []
  line = open(eval_image_list).readlines()
  for index in range(0, eval_batch_size):
    curline = line[iter * eval_batch_size + index]
    [image_name, label_id] = curline.split(' ')
    image = cv2.imread(eval_image_dir + image_name)
    image = cv2.resize(image, (224, 224))
    image = mean_image_subtraction(image)
    image = normalize(image)
    images.append(image)
    labels.append(int(label_id) + 1)
  lb = preprocessing.LabelBinarizer()
  lb.fit(range(0, class_num))
  labels = lb.transform(labels)
  return {"input": images, "labels": labels}

# calib_image_dir = "../../calibration_data/imagenet_images/"
...

```

You are now ready to call the evaluation of the frozen graph with the following script.

```
#!/bin/sh

set -e

# Please set your imagenet validation dataset path here,
IMAGE_DIR=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_images/
IMAGE_LIST=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/val.txt

# Please set your batch size settings here, #IMAGES = VAL_BATCHES * BATCH_SIZE
# Commonly there are 5w image in total for imagenet validation dataset
EVAL_BATCHES=10		#1000
BATCH_SIZE=50

python mobilenet_v2_eval.py \
  --input_frozen_graph float/mobilenet_v2_1.4_224.pb \
  --input_node input \
  --output_node MobilenetV2/Predictions/Reshape_1 \
  --eval_batches $EVAL_BATCHES \
  --batch_size $BATCH_SIZE \
  --eval_image_dir $IMAGE_DIR \
  --eval_image_list $IMAGE_LIST \
  --gpu 0
```

You can copy the avobe code and save it wiht the extension `.sh` and run it with the command `sh <name>.sh` with the `decent` environment activated. The result should be the following.

```
Start Evaluation for 10 Batches...
100% (10 of 10) |#############################################| Elapsed Time: 0:00:29 Time:  0:00:29
Accuracy: Top1: 0.6879999995231628, Top5: 0.9
```

Now, repeat the same proccess -for the quantization model.

```
#!/bin/sh

set -e

# Please set your imagenet validation dataset path here,
IMAGE_DIR=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/imagenet_images/
IMAGE_LIST=/media/arroas/HDD/MinhasCousas/EEI/Mestrado/2_Curso/TFM/Inference_Images/calibration_data/val.txt

# Please set your batch size settings here, #IMAGES = VAL_BATCHES * BATCH_SIZE
# Commonly there are 5w image in total for imagenet validation dataset
EVAL_BATCHES=10		#1000
BATCH_SIZE=50

python mobilenet_v2_eval.py \
  --input_frozen_graph quantize_results/quantize_eval_model.pb \
  --input_node input \
  --output_node MobilenetV2/Predictions/Reshape_1 \
  --eval_batches $EVAL_BATCHES \
  --batch_size $BATCH_SIZE \
  --eval_image_dir $IMAGE_DIR \
  --eval_image_list $IMAGE_LIST \
  --gpu 0
```

The result of the evalutaion should be similar to this one.

```
Start Evaluation for 10 Batches...
100% (10 of 10) |#############################################| Elapsed Time: 0:01:08 Time:  0:01:08
Accuracy: Top1: 0.05599999874830246, Top5: 0.11199999898672104
```

|Accuracy|Frozen Graph      |Quantized Graph    |
|--------|------------------|-------------------|
|Top1    |0.6879999995231628|0.05599999874830246|
|Top5    |0.9               |0.11199999898672104|



There is a problem with the image preprocesing that has produced a great decrease in accuracy.

-----------------------------------------------------------------------------

**Compilation**.

The compilation process is performed with the DNNC tool, for which we create the following script.

```
#!/usr/bin/env bash

net="mobilenet_v2"
CPU_ARCH="arm32"
DNNC_MODE="debug"
dnndk_board="ZedBoard"
dnndk_dcf="../dcf/custom_zedboard.dcf"

echo "Compiling Network ${net}"

# Work space directory
work_dir=$(pwd)

# Path of tensorflow quantization model
model_dir=${work_dir}/quantize_results
# Output directory
output_dir="dnnc_output"

tf_model=${model_dir}/deploy_model.pb

DNNC=dnnc

# Get DNNDK config info
if [ ! -f /etc/dnndk.conf ]; then
    echo "Error: Cannot find /etc/dnndk.conf"
    exit 1
else
    tmp=$(grep "DNNDK_VERSION=" /etc/dnndk.conf)
    dnndk_version=${tmp#DNNDK_VERSION=}
    dnndk_version=${dnndk_version#v}
    echo "DNNDK      : $dnndk_version"
    echo "Board Name : $dnndk_board"
    echo "DCF file   : $dnndk_dcf"
fi

if [ ! -d "$model_dir" ]; then
    echo "Can not found directory of $model_dir"
    exit 1
fi

[ -d "$output_dir" ] || mkdir "$output_dir"

echo "CPU Arch   : $CPU_ARCH"
echo "DNNC Mode  : $DNNC_MODE"
echo "$(dnnc --version)"
$DNNC   --parser=tensorflow                         \
       --frozen_pb=${tf_model}                     \
       --output_dir=${output_dir}                  \
       --dcf=${dnndk_dcf}                          \
       --mode=${DNNC_MODE}                         \
       --cpu_arch=${CPU_ARCH}                      \
       --net_name=${net}
```

When creating a ZedBoard application it is important to make sure the CPU Arch selected is `arm32`, otherwise the DPU model won't work. It is also important to specify where is your board `.dcf` file located. If you are using the Petalinux Xilinx image for ZedBoard that can be donwloaded [here](https://www.xilinx.com/products/design-tools/ai-inference/ai-developer-hub.html#edge), you'll find this file in the `<dnndk_package_v3.1_directory>/host_x86/dcf/ZedBoard.dcf`. If you have a custom project, you can generate the `.dcf` file with the `DLet` tool explained in section When creating a ZedBoard application it is important to make sure the CPU Arch selected is `arm32`, otherwise the DPU model won't work. It is also important to specify where is your board `.dcf` file located. If you are using the Petalinux Xilinx image for ZedBoard, that can be donwloaded [here](https://www.xilinx.com/products/design-tools/ai-inference/ai-developer-hub.html#edge), you'll find this file in the `<dnndk_package_v3.1_directory>/host_x86/dcf/ZedBoard.dcf`. If you have a custom project, you can generate the `.dcf` file with the `DLet` tool explained in section [TensorFlow model](#tensorflow-model), subsection `Network Compilation >> 1. DLet`.

I now re-name the file to `custom_zedboard.dcf`, and execute the DNNC tool.

Now you can run the compilation script, which should have the following output:

```
Compiling Network mobilenet_v2
DNNDK      : 3.1
Board Name : ZedBoard
DCF file   : ../dcf/custom_zedboard.dcf
CPU Arch   : arm32
DNNC Mode  : debug
dnnc version v3.00
DPU Target : v1.4.0
Build Label: Aug  9 2019 05:23:25
Copyright @2019 Xilinx Inc. All Rights Reserved.

[DNNC][Warning] layer [MobilenetV2_Logits_Squeeze] (type: Squeeze) is not supported in DPU, deploy it in CPU instead.
[DNNC][Warning] layer [MobilenetV2_Predictions_Softmax] (type: Softmax) is not supported in DPU, deploy it in CPU instead.

DNNC Kernel topology "mobilenet_v2_kernel_graph.jpg" for network "mobilenet_v2"
DNNC kernel list info for network "mobilenet_v2"
                               Kernel ID : Name
                                       0 : mobilenet_v2_0
                                       1 : mobilenet_v2_1

                             Kernel Name : mobilenet_v2_0
--------------------------------------------------------------------------------
                             Kernel Type : DPUKernel
                               Code Size : 0.48MB
                              Param Size : 5.80MB
                           Workload MACs : 1164.40MOPS
                         IO Memory Space : 1.10MB
                              Mean Value : 0, 0, 0,
                              Node Count : 36
                            Tensor Count : 37
                    Input Node(s)(H*W*C)
              MobilenetV2_Conv_Conv2D(0) : 224*224*3
                   Output Node(s)(H*W*C)
MobilenetV2_Logits_Conv2d_1c_1x1_Conv2D(0) : 1*1*1001


                             Kernel Name : mobilenet_v2_1
--------------------------------------------------------------------------------
                             Kernel Type : CPUKernel
                    Input Node(s)(H*W*C)
              MobilenetV2_Logits_Squeeze : 1*1*1001
                   Output Node(s)(H*W*C)
         MobilenetV2_Predictions_Softmax : 1*1*1001
```






Five results for `tf_mobilenetv2_1.4`.

```
  DPU Task Execution time: 27727us

  DPU Task Execution time: 27731us

  DPU Task Execution time: 27728us

  DPU Task Execution time: 27734us

  DPU Task Execution time: 27731us
```
