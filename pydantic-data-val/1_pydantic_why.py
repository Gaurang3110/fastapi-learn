from dataclasses import Field

from pydantic import BaseModel , EmailStr , AnyUrl , Field
from typing import List , Dict , O2ptional , Annotated

class Patient(BaseModel):
    name: Annotated[str, Field(max_length=50, title='Name of the patient',
                               description='Give the name of the patient in less than 50 chars',
                               examples=['Nitish', 'Amit'])]
    email:EmailStr
    linkedin_url: AnyUrl
    age:int = Field(gt=0,lt=120)
    weight: Annotated[float, Field(gt=0, strict=True)]
    married: Annotated[bool, Field(default=None, description='Is the patient married or not')]
    allergies:Optional[List[str]] = None
    contact_details: Dict[str,str]

# def insert_patient_data(name : str,age : int):
#     if type(name) == str and type(age) == int:
#         if age < 0:
#             raise ValueError('Age cannot be negative')
#         else:
#             print(name)
#             print(age)
#             print('inserted into database')
#     else:
#         raise TypeError('Incorrect data type')

# insert_patient_data("XYZ",25)

patient_info = {'name':'Gaurang' ,"email":"abc@gmail.com" ,"linkedin_url":"http://linkedin.com/1234",  "age":21 , "weight":59 , "married":False,"allergies":['dust','pollen'],"contact_details":{'phone':'89216814'}}

patient1 = Patient(**patient_info)

def insert_data(patient : Patient):
    print(patient.name)
    print(patient.age)
    print('Data Inserted')

def update_data(patient: Patient):

    print(patient.name)
    print(patient.age)
    print(patient.allergies)
    print(patient.married)
    print(patient.linkedin_url)
    print('updated')

insert_data(patient1)
update_data(patient1)


