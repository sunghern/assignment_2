import onnx
import numpy as np
import argparse
import sys
import json
import os
from onnx_opcounter import calculate_params
from collections import Counter

class CLI():
    def __init__(self, onnx_file, config_file):
        self.onnx_file = onnx_file
        self.config_file = config_file
        self.compatibility_flag = True
        self.file_exceed_flag = False
        self.incompatibility_reasons = []
        self.unsupported_ops_num = 0

    def initialize(self):
        self.onnx_model = onnx.load(self.onnx_file)
        self.onnx_file_size = os.path.getsize(self.onnx_file)
        with open(self.config_file, 'r') as f:
            self.json_data = json.load(f)
        self.supported_ops = self.json_data['supported_ops']
        self.unsupported_ops = self.json_data['unsupported_ops']
        self.max_model_size_mb = self.json_data['max_model_size_mb']

    def get_model_size_mb(self, file_size):
        return file_size / (1024 * 1024)
    
    def get_unsupported_ratio(self):
        return self.unsupported_ops_num / len(self.get_node_list()) * 100

    def get_node_list(self):
        node_list = []
        for node in self.onnx_model.graph.node:
            node_list.append(node.op_type)

        return node_list

    def count_operations(self, node_list):
        tmp_dict = {}
        for key, value in Counter(node_list).items():
            tmp_dict[key] = value

        return tmp_dict

    def get_total_params(self):
        return calculate_params(self.onnx_model)

    def analyze_model(self):
        print('*********** Ananlyze ONNX Model ***********')
        print('ONNX Model File Size         :', self.get_model_size_mb(self.onnx_file_size), 'MB')
        print('ONNX Model Total Parameters  :', self.get_total_params())
        print('Used Operations in ONNX Model:', self.count_operations(self.get_node_list()))

    def check_compatibility(self):
        print('*********** Operation Types ***********')
        print('Supported Operations   : ', self.supported_ops)
        print('Unsupported Operations : ', self.unsupported_ops)

        print('\nCheck Compatibility ...')
        if self.get_model_size_mb(self.onnx_file_size) > self.max_model_size_mb:
            self.compatibility_flag = False
            print(f'Model size exceeds the maximum limit: {self.get_model_size_mb(self.onnx_file_size):.2f} MB > {self.max_model_size_mb} MB')
        else:
            print(f'Model size is within the limit: {self.get_model_size_mb(self.onnx_file_size):.2f} MB <= {self.max_model_size_mb} MB')
        
        for op in self.get_node_list():
            if op in self.unsupported_ops:
                self.incompatibility_reasons.append(f'Unsupported operation found: {op}')
                self.unsupported_ops_num += 1

        if self.unsupported_ops_num > 0:
            self.compatibility_flag = False
            for reason in self.incompatibility_reasons:
                print(reason)
            print(f'Unsupported operations ratio: {self.get_unsupported_ratio():.2f}%')
        else:
            print('No unsupported operations found.')

        if self.compatibility_flag:
            print('Error Not Found')
            print('\nThe ONNX Model Is COMPATIBLE.')
        else:
            print('Error Found')
            print('\nThe ONNX Model Is INCOMPATIBLE.')

    def summary(self):

        for op in self.get_node_list():
            if op in self.unsupported_ops:
                self.incompatibility_reasons.append('{op}')
                self.unsupported_ops_num += 1

        if self.get_model_size_mb(self.onnx_file_size) > self.max_model_size_mb:
            self.compatibility_flag = False   
        
        if self.unsupported_ops_num > 0:
            self.compatibility_flag = False

        print('******************** Measured *  Max  *')
        print(f'* Model Size(MB)   *    {self.get_model_size_mb(self.onnx_file_size):.0f}' + '     *' + f'  {self.max_model_size_mb}  *')
        print('******************** Num ops  * Ratio * ')
        print(f'* Unsupported Ops  *    {self.unsupported_ops_num}' + '     * ' + f'{self.get_unsupported_ratio():.1f}%  *')
        print('***********************************')
        print('* Is Compatible?   * ', 'O' if self.compatibility_flag else 'X', ' *')
        print('**************************')

mode = sys.argv[1]
cli = CLI(sys.argv[2], sys.argv[3])
cli.initialize()

if mode == 'analyze':
    cli.analyze_model()
elif mode == 'check_compatibility':
    cli.check_compatibility()
elif mode == 'summary':
    cli.summary()
else:
    print('Unknown mode')
    sys.exit(1)