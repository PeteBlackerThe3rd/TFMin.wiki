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

* Insert AHS paper citation here.

### Guides

[Installation Guide](/Installation-Guide) : Describes how to install and test the library, as well as the additional steps
required to be able to cross-compile and test LEON 3 compatable versions of TensorFlow models.

[Tutorial 1](/tutorials/Tutorial-1-Exporting-a-Basic-MNIST-Classifier) : Training and Exporting a Simple MNIST
Classifier

[Tutorial 2](/tutorials/Tutorial-2-Evaluating-the-Runtime-of-a-Model) : Evaluating the Runtime of the MNIST
Classifier

[Tutorial 3](/tutorials/Tutorial-3-Validating-the-Accuracy-of-a-Model) : Validating the Accuracy of a Model

[Tutorial 4](/tutorials/Tutorial-4-Adding-Support-for-More-Operations) : Adding Support for More Operations

[Tutorial 5](/tutorials/Tutorial-5-Building-Code-for-the-LEON-3) : Building Code for the LEON 3

[Code Reference](/reference/index) : Doxygen reference documentation
