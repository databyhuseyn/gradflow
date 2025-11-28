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
        try:
            subprocess.check_output(['nvcc', '--version'])
        except OSError:
            print("Warning: nvcc not found. CUDA extensions will not be compiled.")
            return # Skip if no CUDA

        # Check build_temp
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
        
        ext.sources = cpp_sources
        ext.extra_objects = []
        
        import pybind11
        import sysconfig
        
        for source in cu_sources:
            obj_file = os.path.join(self.build_temp, os.path.basename(source) + ('.obj' if os.name == 'nt' else '.o'))
            
            nvcc_cmd = [
                'nvcc', '-c', source, '-o', obj_file,
                '-O3', 
            ]
            if os.name == 'nt':
                nvcc_cmd.extend(['-Xcompiler', '/MD'])
            else:
                nvcc_cmd.extend(['-Xcompiler', '-fPIC'])
            
            # Includes
            nvcc_cmd.extend(['-I', pybind11.get_include()])
            nvcc_cmd.extend(['-I', sysconfig.get_path('include')])
            
            print(f"Building CUDA source: {' '.join(nvcc_cmd)}")
            subprocess.check_call(nvcc_cmd)
            ext.extra_objects.append(obj_file)
            
        if os.name == 'nt':
            ext.libraries = ['cudart']
        else:
            ext.libraries = ['cudart']

        super().build_extensions()

setup(
    name='tinyflow_robotics',
    version='1.0',
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            'tinyflow_cuda', 
            [
                'tinyflow/cuda/bindings.cpp', 
                'tinyflow/cuda/kernels.cu',
                'tinyvio/imu_preintegration.cu'
            ],
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension,
    },
    install_requires=['numpy'],
    setup_requires=['pybind11', 'numpy'],
)
