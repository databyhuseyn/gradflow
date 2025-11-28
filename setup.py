import os
import sys
from setuptools import setup, Extension, find_packages
from setuptools.command.build_ext import build_ext
import subprocess

class CUDAExtension(Extension):
    def __init__(self, name, sources, *args, **kwargs):
        super().__init__(name, sources, *args, **kwargs)

class BuildExtension(build_ext):
    def build_extensions(self):
        # Check for nvcc
        try:
            subprocess.check_output(['nvcc', '--version'])
        except OSError:
            print("Warning: nvcc not found. CUDA extensions will not be compiled.")
            return 
        
        # Ensure build temp exists
        if not os.path.exists(self.build_temp):
            os.makedirs(self.build_temp)

        for ext in self.extensions:
            if isinstance(ext, CUDAExtension):
                self.build_cuda_extension(ext)
            else:
                super().build_extension(ext)

    def build_cuda_extension(self, ext):
        cu_sources = [s for s in ext.sources if s.endswith('.cu')]
        cpp_sources = [s for s in ext.sources if not s.endswith('.cu')]

        # We remove .cu files from the main sources list so setuptools doesn't try to compile them as C++
        ext.sources = cpp_sources
        
        # Compile CUDA sources
        for source in cu_sources:
            obj_file = os.path.join(self.build_temp, os.path.basename(source) + ('.obj' if os.name == 'nt' else '.o'))
            
            # NVCC flags
            nvcc_cmd = [
                'nvcc', '-c', source, '-o', obj_file,
                '-O3'
            ]
            
            if os.name == 'nt':
                nvcc_cmd.extend(['-Xcompiler', '/MD'])
            else:
                nvcc_cmd.extend(['-Xcompiler', '-fPIC'])

            # Include headers for pybind11 and python
            # We need to lazily import these as they are setup_requires
            import pybind11
            import sysconfig
            nvcc_cmd.extend(['-I', pybind11.get_include()])
            nvcc_cmd.extend(['-I', sysconfig.get_path('include')])
            
            print(f"Building CUDA source: {' '.join(nvcc_cmd)}")
            subprocess.check_call(nvcc_cmd)
            
            if ext.extra_objects is None:
                ext.extra_objects = []
            ext.extra_objects.append(obj_file)

        # Add libraries
        if os.name == 'nt':
            ext.libraries = ['cudart']
        else:
            ext.libraries = ['cudart']

        super().build_extensions()

setup(
    name='gradflow',
    version='0.2',
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            'gradflow_cuda', 
            ['gradflow/cuda/bindings.cpp', 'gradflow/cuda/kernels.cu'],
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension,
    },
    install_requires=['numpy'],
    setup_requires=['pybind11', 'numpy'],
)
