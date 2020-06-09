TFMin : The TensorFlow to Minimal C++ Converter
---

### Introduction

The TFMin library can be used to convert a TensorFlow graph within a python script into c++ 11 
code with dependencies on only the standard libraries and the Eigen linear algebra library. This allows the produced code
to be compiled on small computers and embedded systems. Unlike the standard c++
implementation of TensorFlow the binaries produced by TFMin
do not have dependencies on large shared object libraries. These dependencies can make
implementing this code on embedded systems, difficult or impossible.
There are two parts to this package, a python library that is used to analyse and export
the flow graph to c++ code and a header only c++ library containing the operations that
is needed to compile the generated code.

This project was developed by Pete Blacker during his PhD in the On-board Data Handling Group at Surrey Space Centre, while researching deep learning approaches for common challenges on-board Mars rovers. This work is sponsored and supported
by Airbus.

If you use this library in further research please cite the following publication:

* [Blacker, P., Bridges, C.P., Hadfield, S., 2019, July. Rapid Prototyping of Deep Learning Models on Radiation Hardened CPUs. In Thirteenth NASA/ESA Conference on Adaptive Hardware and Systems (AHS 2019). IEEE.](http://epubs.surrey.ac.uk/852310/1/Rapid%20Prototyping%20of%20Deep%20Learning%20Models%20on%20Radiation%20Hardened%20CPUs.pdf)

### Guides

[Installation Guide](/Installation-Guide) : Describes how to install and test the library.

[Tutorial 1](/tutorials/Tutorial-1-Exporting-a-Basic-MNIST-Classifier) : Training and Exporting a Simple MNIST
Classifier

[Tutorial 2](/tutorials/Tutorial-2-Evaluating-the-Runtime-of-a-Model) : Evaluating the Runtime of the MNIST
Classifier

[Tutorial 3](/tutorials/Tutorial-3-Validating-the-Accuracy-of-a-Model) : Validating the Accuracy of a Model

[Tutorial 4](/tutorials/Tutorial-4-Adding-Support-for-More-Operations) : Adding Support for More Operations
