
### Basic Installation

##### Prerequisites
* [TensorFlow Version 1.4.0 or higher](https://www.tensorflow.org/install)
* Python3
* [Eigen Linear Algebra Library Version 3.3.7 or higher](https://bitbucket.org/eigen/eigen/src/default/)

##### Step 1 - Download Repository
Clone this respository to a location of your choice.

##### Step 2 - Setup Environment Variables
To be able to use the TFMin library, its location needs to be added to two paths. the
`PYTHONPATH` so that the `tf_min` module can be found and the `CPLUS_INCLUDE_PATH` so that the C++
header only support library can be found.

The `install.bash` script provided in the root of the repository will automatically add to required exports to your
`.bashrc` file and add the environment variables of your current session as below.

```bash
$ cd <path of cloned repo>
$ ./install.bash
Updating your .bashrc file to include the paths required by the TFMin library
Updating current environment variables
TFMin installation complete
$ 
```

##### Step 3 - Testing your Installation
You are now ready to run the first example to test that your installation is complete. Go into the 
`examples/mnist_dense` folder and run the `mnist_train_and_export.py` script as shown below. By default
it runs for 10k training steps but we haven't got all day so we recommend training it for about 500 steps:

```bash
$ cd examples/mnist_dense
$ python3 mnist_train_and_export.py --max_steps=500
Getting training data
Extracting /tmp/tensorflow/mnist/input_data/train-images-idx3-ubyte.gz
Extracting /tmp/tensorflow/mnist/input_data/train-labels-idx1-ubyte.gz
Extracting /tmp/tensorflow/mnist/input_data/t10k-images-idx3-ubyte.gz
Extracting /tmp/tensorflow/mnist/input_data/t10k-labels-idx1-ubyte.gz
Done
2019-05-03 17:05:26.393442: I tensorflow/core/platform/cpu_feature_guard.cc:137] Your CPU supports instructions that this TensorFlow binary was not compiled to use: SSE4.1 SSE4.2 AVX AVX2 FMA
2019-05-03 17:05:26.502897: I tensorflow/stream_executor/cuda/cuda_gpu_executor.cc:892] successful NUMA node read from SysFS had negative value (-1), but there must be at least one NUMA node, so returning NUMA node zero
2019-05-03 17:05:26.503299: I tensorflow/core/common_runtime/gpu/gpu_device.cc:1030] Found device 0 with properties: 
name: GeForce GTX 1070 major: 6 minor: 1 memoryClockRate(GHz): 1.645
pciBusID: 0000:01:00.0
totalMemory: 7.92GiB freeMemory: 7.08GiB
2019-05-03 17:05:26.503324: I tensorflow/core/common_runtime/gpu/gpu_device.cc:1120] Creating TensorFlow device (/device:GPU:0) -> (device: 0, name: GeForce GTX 1070, pci bus id: 0000:01:00.0, compute capability: 6.1)
Training MNIST Classifier [########################################] 100.00% Accuracy is 0.9402
Using TFMin library to export minimal C++ implimentation of this TensorFlow graph.
[1] output tensors found okay.
  <"layer2/activation:0" with size (?, 10)>
    [Add "layer2/Wx_plus_b/add"]  Grads
    |<"layer2/Wx_plus_b/MatMul:0" with size (?, 10)>
    |  [MatMul "layer2/Wx_plus_b/MatMul"]  Grads
    |  |<"layer1/activation/Maximum:0" with size (?, 300)>
    |  |  [Maximum "layer1/activation/Maximum"]  Grads
    |  |  |<"layer1/activation/mul:0" with size (?, 300)>
    |  |  |  [Mul "layer1/activation/mul"]  Grads
    |  |  |  |<"layer1/activation/alpha:0" with size ()>
    |  |  |  |  [Const "layer1/activation/alpha"] 
    |  |  |  |<"layer1/Wx_plus_b/add:0" with size (?, 300)>
    |  |  |     [Add "layer1/Wx_plus_b/add"]  Grads
    |  |  |     |<"layer1/Wx_plus_b/MatMul:0" with size (?, 300)>
    |  |  |     |  [MatMul "layer1/Wx_plus_b/MatMul"]  Grads
    |  |  |     |  |<"input/x-input:0" with size (?, 784)>
    |  |  |     |  |  [Placeholder "input/x-input"] 
    |  |  |     |  |<"layer1/weights/Variable/read:0" with size (784, 300)>
    |  |  |     |     [VariableV2 "layer1/weights/Variable"] 
    |  |  |     |<"layer1/biases/Variable/read:0" with size (300,)>
    |  |  |        [VariableV2 "layer1/biases/Variable"] 
    |  |  |<"layer1/Wx_plus_b/add:0" with size (?, 300)>
    |  |     [Add "layer1/Wx_plus_b/add"]  Grads
    |  |      . . .
    |  |<"layer2/weights/Variable/read:0" with size (300, 10)>
    |     [VariableV2 "layer2/weights/Variable"] 
    |<"layer2/biases/Variable/read:0" with size (10,)>
       [VariableV2 "layer2/biases/Variable"] 
-------------------------------------
Analysed flow-graph
All operations in model are supported by TFMin.
Optimised memory map.
Generated constructor
Generated inference method.
Generated validation method.
Generated timing method.
Generated data header.
Complete
$ 
```

If you're seeing the output above then you've successfully tested the python part of the TFMin library. The 
exporter will have created a new folder `tfmin_generated` and generated the following code files within in:
* mnist_model.cpp
* mnist_model.h
* mnist_model_data.h

Next we'll test the C++ part of the library by building the generated code. Go into the `cpp_project` folder 
Make the code and execute the created `native_test` binary:

```bash
$ cd cpp_project
$ make
Building implementation of mnist model
Build succeeded.
$ ./native_test
Running model plain.
Done.
about to verify terrain model.
Validating model computations against stored results from TensorFlow
Eigen Version 3.3.90
About to perform MatMul operation [layer1/Wx_plus_b/MatMul]
Passed
About to perform Add operation [layer1/Wx_plus_b/add]
Passed
About to perform Mul operation [layer1/activation/mul]
Passed
About to perform Maximum operation [layer1/activation/Maximum]
Passed
About to perform MatMul operation [layer2/Wx_plus_b/MatMul]
Passed
About to perform Add operation [layer2/Wx_plus_b/add]
Passed
Verification Passed.
get time performance of model.
Operating timing results for 
0.000123 seconds, layer1/Wx_plus_b/MatMul
2.00002e-06 seconds, layer1/Wx_plus_b/add
1.99955e-06 seconds, layer1/activation/mul
2.00002e-06 seconds, layer1/activation/Maximum
1.00001e-05 seconds, layer2/Wx_plus_b/MatMul
2.00002e-06 seconds, layer2/Wx_plus_b/add
0.000140999, Total duration
Completed running MNIST demo.
$ 
```

If you've managed to build and run the project above, then congratulations your installation was
successful. Now you're ready to work through the tutorials.

[First Tutorial](/Tutorials/Tutorial-1-Exporting-a-Basic-MNIST-Classifier) - Exporting a basic MNIST Classifier

##### Troubleshooting
TODO

