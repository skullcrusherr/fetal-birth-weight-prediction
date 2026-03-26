from django.urls import path
from .views import home, history, record_detail, delete_record
from .views import signup


urlpatterns = [
    path("", home, name="home"),
    path("history/", history, name="history"),
    path("history/<int:record_id>/", record_detail, name="record_detail"),
    path("history/<int:record_id>/delete/", delete_record, name="delete_record"),
    path("signup/", signup, name="signup"),
]